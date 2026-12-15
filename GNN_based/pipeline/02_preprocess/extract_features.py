#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2 — 46만 포즈의 3D 포켓 그래프를 만들어 캐시합니다.

Step 1 이 만든 pose 단위 표(`out/prepare_splits/{train,val,test}.csv`)를 읽어, 포즈마다
`.cif` 를 파싱하고 리간드 반경 `pocket_cutoff`(6.0Å) 안의 단백질 원자로 그래프를 만듭니다.
산출물은 **모든 GNN 모델이 100% 공유**합니다 — 한 번만 돌립니다.

**consensus 와 confidence 는 다시 계산하지 않습니다.**
기존 `XGBoost_based`(41번 consensus, 08번 learned)이 460,300 포즈 전부에 대해 이미
계산해 두었고, 그 결과가 `out/feature_matrix_all/44_run_integrate_v2_v3/unified_all.parquet`
에 있습니다. 여기서는 포즈 키로 join 해서 가져옵니다. 그래야

  - 가장 비싼 계산(자기동형 열거를 포함한 100x100 대칭 보정 RMSD)을 반복하지 않고,
  - 기존 XGBoost 계열과 **똑같은 global feature** 를 쓰게 되어 두 접근의 수치를
    나란히 놓을 수 있습니다. 성능 차이가 3D 그래프 덕인지 구현 차이인지 헷갈리지 않습니다.

[GT 금지 규칙] global feature 는 **이름을 적어 둔 열만** 가져옵니다. 저 parquet 에는
`sc_rmsd` 를 비롯한 GT 유래 열도 들어 있어서, 통째로 가져오면 정답이 입력으로 샙니다.
`sc_rmsd` 는 Step 1 의 CSV 에서 **라벨로만** 따로 싣습니다.

**엣지는 저장하지 않습니다.** 원자 좌표와 피처만 캐시하고 엣지는 학습 때 만듭니다
(`src/graph_builder.py` 머리말 참고).

실행:
    python extract_features.py                    # 파일럿 — 시스템 4개만
    python extract_features.py --scope full       # 전체 (sbatch 로 제출하세요)
    python extract_features.py --scope full --resume   # 중단된 지점부터
"""
import sys

sys.dont_write_bytecode = True

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import pickle
import signal
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'extract_features_1.0.0'
OUT_NAME = 'extract_features'
SPLIT_NAME = 'prepare_splits'
DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))
POSE_KEYS = ('system_id', 'model', 'seed', 'sample')
PILOT_SYSTEMS = 4


# ────────────────────────────────────────────────────────────────────────────
# 쓰기 보호 — WORK_DIR 밖으로는 한 바이트도 나가지 않습니다.
# ────────────────────────────────────────────────────────────────────────────

_WRITE_ROOT = None


def _guard_write(path):
    """쓰기 대상이 WORK_DIR 안인지 검사합니다."""
    if _WRITE_ROOT is None:
        raise RuntimeError('쓰기 루트가 등록되지 않았습니다.')
    target = Path(os.path.abspath(path))
    try:
        target.relative_to(_WRITE_ROOT)
    except ValueError:
        raise RuntimeError(f'WORK_DIR 밖으로 쓰려고 했습니다(거부): {target}') from None
    current = _WRITE_ROOT
    for part in target.relative_to(_WRITE_ROOT).parts:
        current = current / part
        if current.is_symlink():
            raise RuntimeError(f'출력 경로에 심볼릭 링크가 있습니다(거부): {current}')
    return target


def safe_mkdir(path):
    target = _guard_write(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_text(path, text, overwrite=True):
    target = _guard_write(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f'기존 파일을 덮어쓰지 않습니다: {target}')
    target.write_text(text, encoding='utf-8')
    return target


def write_json(path, value):
    return write_text(path, json.dumps(_jsonable(value), ensure_ascii=False, indent=2) + '\n')


def write_csv(path, rows, fields):
    target = _guard_write(path)
    with target.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fields})
    return target


def _jsonable(value):
    import numpy as np
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        f = float(value)
        return None if f != f else f
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and value != value:
        return None
    return value


def load_src_module(name):
    """WORK_DIR/src/<name>.py 를 위로 올라가며 찾아 불러옵니다."""
    found = next((d / 'src' / f'{name}.py' for d in Path(__file__).resolve().parents
                  if (d / 'src' / f'{name}.py').is_file()), None)
    if found is None:
        raise RuntimeError(f'src/{name}.py 를 찾지 못했습니다.')
    spec = importlib.util.spec_from_file_location(f'gnn_src_{name}', found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ────────────────────────────────────────────────────────────────────────────
# 워커 — 시스템 하나의 포즈 전부를 처리합니다
# ────────────────────────────────────────────────────────────────────────────

_WORKER_GB = None


@contextmanager
def time_limit(seconds):
    """포즈 하나에 시간 상한을 둡니다(Unix 신호 기반).

    왜 필요한가: 대칭이 심한 리간드에서 부분구조 매칭이 조합 폭발을 일으킬 수 있습니다.
    `maxMatches` 는 **찾은 개수** 상한이지 **탐색량** 상한이 아니라서, 한 포즈가 몇 시간을
    먹고 작업 전체를 멈춰 세웁니다(실제로 4,045개 중 한 시스템에서 30분 이상 멈췄습니다).
    상한을 넘기면 그 포즈만 버리고 다음으로 갑니다.
    """
    if not seconds or not hasattr(signal, 'SIGALRM'):
        yield
        return

    def handler(signum, frame):
        raise TimeoutError(f'{seconds}초를 넘겼습니다')

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _graph_builder():
    global _WORKER_GB
    if _WORKER_GB is None:
        _WORKER_GB = load_src_module('graph_builder')
    return _WORKER_GB


def process_system(task):
    """시스템 하나의 포즈들을 그래프로 만듭니다(워커 프로세스에서 실행).

    같은 시스템의 포즈는 리간드 템플릿(SMILES)과 CCD 코드를 공유하므로 한 번만 읽습니다.
    """
    system_id, data_dir, poses, options = task
    gb = _graph_builder()
    out = {'system_id': system_id, 'graphs': [], 'rows': [], 'error': ''}

    system_dir = Path(data_dir) / system_id
    ligand_ccd, smiles = None, None
    try:
        manifest = json.loads((system_dir / 'manifest.json').read_text(encoding='utf-8'))
        ligand_ccd = manifest.get('ligand_ccd')
    except Exception as exc:
        out['error'] = f'manifest: {type(exc).__name__}: {exc}'
    if ligand_ccd:
        for candidate in (system_dir / 'ligands' / f'{ligand_ccd}.smi',):
            if candidate.is_file():
                try:
                    smiles = gb.read_smiles(candidate)
                except Exception:
                    smiles = None
    if smiles is None:
        lig_dir = system_dir / 'ligands'
        if lig_dir.is_dir():
            for candidate in sorted(lig_dir.glob('*.smi')):
                try:
                    smiles = gb.read_smiles(candidate)
                    break
                except Exception:
                    continue

    for pose in poses:
        row = {'pose_id': pose['pose_id'], 'system_id': system_id,
               'model': pose['model'], 'seed': pose['seed'], 'sample': pose['sample'],
               'split': pose['split'], 'status': 'ok', 'error': '',
               'n_nodes': 0, 'n_ligand_atoms': 0, 'n_pocket_atoms': 0,
               'n_ligand_residues': 0, 'ligand_resnames': '', 'ligand_rule': '',
               'ligand_status': '', 'mean_plddt': ''}
        try:
            with time_limit(options.get('pose_timeout_seconds')):
                graph = gb.build_pose_graph(
                    pose['cif_path'], ligand_ccd, smiles,
                    pocket_cutoff=options['pocket_cutoff'],
                    max_pocket_atoms=options['max_pocket_atoms'])
        except TimeoutError as exc:
            # 이 포즈만 버리고 넘어갑니다. 작업 전체가 멈추는 것보다 낫습니다.
            row['status'] = 'timeout'
            row['error'] = f'TimeoutError: {exc}'[:300]
            out['rows'].append(row)
            continue
        except Exception as exc:
            row['status'] = 'graph_error'
            row['error'] = f'{type(exc).__name__}: {exc}'[:300]
            out['rows'].append(row)
            continue

        row.update(n_nodes=int(graph['x'].shape[0]),
                   n_ligand_atoms=graph['n_ligand_atoms'],
                   n_pocket_atoms=graph['n_pocket_atoms'],
                   n_ligand_residues=graph['n_ligand_residues'],
                   ligand_resnames=graph['ligand_residue_names'],
                   ligand_rule=graph['ligand_rule'],
                   ligand_status=graph['ligand_status'],
                   mean_plddt=round(graph['mean_plddt'], 3))
        if graph['ligand_status'] == 'element_only':
            # 원자 순서를 맞추지 못한 포즈입니다. 버리지는 않고 표시만 남깁니다.
            row['status'] = 'ok_no_template'
        record = {
            'pose_id': pose['pose_id'], 'system_id': system_id,
            'model': pose['model'], 'seed': int(pose['seed']), 'sample': int(pose['sample']),
            'split': pose['split'],
            'x': graph['x'].astype('float16'),
            'pos': graph['pos'].astype('float32'),
            'is_ligand': graph['is_ligand'],
            'n_ligand': int(graph['n_ligand_atoms']),
            'ligand_status': graph['ligand_status'],
        }
        out['graphs'].append((pose['pose_id'], record))
        out['rows'].append(row)
    return out


# ────────────────────────────────────────────────────────────────────────────
# 입력 읽기
# ────────────────────────────────────────────────────────────────────────────

def load_config(path):
    """prepare_splits.py 와 같은 규칙으로 설정을 읽습니다(extends 포함)."""
    module = load_src_module('run_readme')     # src 가 보이는지 먼저 확인
    del module
    spec_path = next((d / 'pipeline' / '01_split' / 'prepare_splits.py'
                      for d in Path(__file__).resolve().parents
                      if (d / 'pipeline' / '01_split' / 'prepare_splits.py').is_file()), None)
    if spec_path is None:
        raise RuntimeError('pipeline/01_split/prepare_splits.py 를 찾지 못했습니다(설정 파서 재사용).')
    spec = importlib.util.spec_from_file_location('gnn_prepare_splits', spec_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_config(path), module


def load_pose_table(split_dir, skip_systems):
    """train/val/test.csv 를 읽어 시스템별로 묶습니다."""
    import pandas as pd
    frames = []
    for name in ('train', 'val', 'test'):
        path = split_dir / f'{name}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Step 1 산출물이 없습니다: {path}')
        frames.append(pd.read_csv(path, low_memory=False))
    table = pd.concat(frames, ignore_index=True)
    before = len(table)
    if skip_systems:
        table = table[~table['system_id'].isin(skip_systems)]
    return table, before


def load_global_features(parquet_path, columns, keys=POSE_KEYS):
    """기존 feature 행렬에서 **이름을 적은 열만** 가져옵니다.

    통째로 읽지 않는 이유: 그 parquet 에는 sc_rmsd 같은 GT 유래 열이 함께 있습니다.
    """
    import pandas as pd
    import pyarrow.parquet as pq
    # 열 이름만 먼저 확인합니다. 259MB 를 통째로 읽지 않습니다.
    schema_names = set(pq.ParquetFile(parquet_path).schema.names)
    missing = [c for c in columns if c not in schema_names]
    if missing:
        raise ValueError(f'feature 행렬에 없는 열입니다: {missing}\n'
                         f'설정의 preprocess.global_feature_columns 를 확인하세요.')
    for key in keys:
        if key not in schema_names:
            raise ValueError(f'feature 행렬에 포즈 키 열이 없습니다: {key}')
    frame = pd.read_parquet(parquet_path, columns=list(keys) + list(columns))
    frame['system_id'] = frame['system_id'].astype(str)
    frame['model'] = frame['model'].astype(str)
    frame['seed'] = frame['seed'].astype(int)
    frame['sample'] = frame['sample'].astype(int)
    return frame


# ────────────────────────────────────────────────────────────────────────────
# 본 실행
# ────────────────────────────────────────────────────────────────────────────

def run(args):
    global _WRITE_ROOT
    started = time.perf_counter()
    work_dir = Path(os.path.abspath(args.work_dir))
    _WRITE_ROOT = work_dir

    config_path = args.config or (work_dir / 'configs' / 'default_config.yaml')
    if not Path(config_path).is_file():
        raise FileNotFoundError(f'설정 파일이 없습니다: {config_path}')
    config, splits_module = load_config(config_path)
    cfg = splits_module.config_get

    out_dir = safe_mkdir(work_dir / 'out' / OUT_NAME)
    for name in ('tmp', 'cache'):
        safe_mkdir(work_dir / name)
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(work_dir / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(work_dir / 'cache')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(key, '1')

    print('=' * 78, flush=True)
    print('STEP 2 — 3D 포켓 그래프 추출', flush=True)
    print('=' * 78, flush=True)

    # ── 입력 해석 ───────────────────────────────────────────────────────────
    split_dir = work_dir / 'out' / SPLIT_NAME
    resolved = {}
    resolved_path = split_dir / 'resolved_paths.json'
    if resolved_path.is_file():
        resolved = json.loads(resolved_path.read_text(encoding='utf-8'))
    data_dir = args.data_dir or resolved.get('data_dir') or cfg(config, 'paths', 'data_dir')
    if not data_dir or not Path(data_dir).is_dir():
        raise FileNotFoundError(f'DATA_DIR 을 찾지 못했습니다: {data_dir}')

    feature_parquet = (args.feature_parquet
                       or cfg(config, 'paths', 'feature_matrix_parquet'))
    if not feature_parquet or not Path(feature_parquet).is_file():
        raise FileNotFoundError(
            f'기존 feature 행렬을 찾지 못했습니다: {feature_parquet}\n'
            '설정의 paths.feature_matrix_parquet 를 확인하세요.')

    global_columns = list(cfg(config, 'preprocess', 'global_feature_columns', default=[]))
    if not global_columns:
        raise ValueError('설정에 preprocess.global_feature_columns 가 비어 있습니다. '
                         'GT 유래 열이 섞이지 않도록 쓸 열을 명시해야 합니다.')
    pocket_cutoff = float(cfg(config, 'graph', 'pocket_cutoff', default=6.0))
    max_pocket_atoms = cfg(config, 'preprocess', 'max_pocket_atoms', default=None)
    workers = int(args.workers if args.workers is not None
                  else cfg(config, 'preprocess', 'num_workers', default=32))
    backend = args.cache_format or cfg(config, 'preprocess', 'cache_format', default='blobpack')
    skip_unlabeled = bool(cfg(config, 'preprocess', 'skip_unlabeled_systems', default=True))

    print(f'WORK_DIR        : {work_dir}', flush=True)
    print(f'DATA_DIR        : {data_dir}', flush=True)
    print(f'feature 행렬    : {feature_parquet}', flush=True)
    print(f'캐시 형식       : {backend} | 워커 {workers} | 포켓 반경 {pocket_cutoff}Å', flush=True)

    # ── 포즈 목록 ───────────────────────────────────────────────────────────
    skip_systems = set()
    unlabeled_path = split_dir / 'unlabeled_systems.txt'
    if skip_unlabeled and unlabeled_path.is_file():
        skip_systems = {line.strip() for line in
                        unlabeled_path.read_text(encoding='utf-8').splitlines() if line.strip()}
    table, before = load_pose_table(split_dir, skip_systems)
    print('-' * 78, flush=True)
    print('[1/4] 포즈 목록', flush=True)
    print(f'  Step 1 포즈     : {before:,}', flush=True)
    print(f'  라벨 없는 시스템 제외: {len(skip_systems):,} 시스템 '
          f'-> 남은 포즈 {len(table):,}', flush=True)

    # ── global feature join ────────────────────────────────────────────────
    print('-' * 78, flush=True)
    print('[2/4] global feature 가져오기 (재계산하지 않습니다)', flush=True)
    features = load_global_features(feature_parquet, global_columns)
    import numpy as np
    table = table.merge(features, on=list(POSE_KEYS), how='left', indicator=True)
    matched = int((table['_merge'] == 'both').sum())
    print(f'  요청한 열       : {len(global_columns)}개', flush=True)
    print(f'  join 성공       : {matched:,} / {len(table):,} '
          f'({matched / max(1, len(table)) * 100:.2f}%)', flush=True)
    missing_rows = int(len(table) - matched)
    if missing_rows:
        print(f'  경고: {missing_rows:,} 포즈가 feature 행렬에 없습니다. '
              f'global feature 는 결측(NaN)으로 둡니다.', flush=True)
    table = table.drop(columns=['_merge'])

    # ── 대상 시스템 선정 ────────────────────────────────────────────────────
    by_system = defaultdict(list)
    for row in table.to_dict('records'):
        by_system[row['system_id']].append(row)
    systems = sorted(by_system)
    if args.scope == 'pilot':
        systems = systems[:args.max_systems or PILOT_SYSTEMS]
    elif args.max_systems:
        systems = systems[:args.max_systems]

    done_path = out_dir / 'done_systems.txt'
    if args.resume:
        # **캐시에 실제로 들어 있는지**로 판단합니다. done_systems.txt 만 믿으면,
        # 인덱스가 저장되기 전에 작업이 끊겼을 때 "끝났다고 적혀 있지만 읽을 수 없는"
        # 시스템을 건너뛰어 빈 구멍이 생깁니다.
        recorded = set()
        if done_path.is_file():
            recorded = {l.strip() for l in
                        done_path.read_text(encoding='utf-8').splitlines() if l.strip()}
        cached = set()
        try:
            probe = load_src_module('pose_cache').CacheReader(out_dir)
            try:
                cached = set(probe.keys())
            finally:
                probe.close()
        except Exception as exc:
            print(f'  --resume: 기존 캐시를 읽지 못했습니다({exc}). 처음부터 돌립니다.', flush=True)

        def finished(system):
            ids = [r['pose_id'] for r in by_system[system]]
            if all(i in cached for i in ids):
                return True
            # 일부 포즈가 실패한 시스템: 기록이 있고 캐시에도 들어 있으면 끝난 것으로 봅니다.
            return system in recorded and any(i in cached for i in ids)

        keep = [s for s in systems if not finished(s)]
        print(f'  --resume: 캐시 기준으로 {len(systems) - len(keep):,} 시스템을 건너뜁니다 '
              f'(기록상 {len(recorded):,}, 캐시된 포즈 {len(cached):,}).', flush=True)
        systems = keep
    total_poses = sum(len(by_system[s]) for s in systems)
    print(f'  처리 대상       : 시스템 {len(systems):,} · 포즈 {total_poses:,} '
          f'(scope={args.scope})', flush=True)
    if not systems:
        print('처리할 시스템이 없습니다.', flush=True)
        return 0

    # ── 그래프 추출 ─────────────────────────────────────────────────────────
    print('-' * 78, flush=True)
    print('[3/4] 그래프 추출', flush=True)
    pose_timeout = (args.pose_timeout if args.pose_timeout is not None
                    else cfg(config, 'preprocess', 'pose_timeout_seconds', default=30))
    options = {'pocket_cutoff': pocket_cutoff,
               'max_pocket_atoms': int(max_pocket_atoms) if max_pocket_atoms else None,
               'pose_timeout_seconds': float(pose_timeout) if pose_timeout else None}
    print(f'  포즈당 시간 상한: {options["pose_timeout_seconds"]}초 '
          f'(넘기면 그 포즈만 버리고 계속합니다)', flush=True)
    tasks = [(s, str(data_dir),
              [{'pose_id': r['pose_id'], 'model': r['model'], 'seed': r['seed'],
                'sample': r['sample'], 'split': r['split'], 'cif_path': r['cif_path']}
               for r in by_system[s]], options) for s in systems]

    cache = load_src_module('pose_cache')
    writer = cache.CacheWriter(out_dir, backend, guard=_guard_write,
                               append=bool(args.resume), map_size_gb=args.map_size_gb)
    global_lookup = {r['pose_id']: r for r in table.to_dict('records')}
    status_rows, status_counts, ligand_counts = [], Counter(), Counter()
    rule_counts = Counter()
    # train 만으로 정규화 통계를 모읍니다(검증·테스트를 보면 누수입니다).
    acc_n = np.zeros(len(global_columns), dtype=np.float64)
    acc_sum = np.zeros(len(global_columns), dtype=np.float64)
    acc_sq = np.zeros(len(global_columns), dtype=np.float64)
    done_handle = _guard_write(done_path).open('a', encoding='utf-8')
    finished = 0

    def consume(result):
        nonlocal finished
        for row in result['rows']:
            status_rows.append(row)
            status_counts[row['status']] += 1
            if row['ligand_status']:
                ligand_counts[row['ligand_status']] += 1
            if row.get('ligand_rule'):
                rule_counts[row['ligand_rule']] += 1
        for pose_id, record in result['graphs']:
            source = global_lookup.get(pose_id, {})
            values = np.array([source.get(c, np.nan) for c in global_columns],
                              dtype=np.float32)
            record['global'] = values
            record['global_names'] = global_columns
            label = source.get('sc_rmsd')
            record['sc_rmsd'] = np.float32(label if label is not None and label == label
                                           else np.nan)
            if record['split'] == 'train':
                finite = np.isfinite(values)
                acc_n[finite] += 1
                acc_sum[finite] += values[finite]
                acc_sq[finite] += values[finite].astype(np.float64) ** 2
            writer.put(pose_id, cache.encode_graph(record))
        done_handle.write(result['system_id'] + '\n')
        done_handle.flush()        # 버퍼에 남겨두면 중간에 죽을 때 기록이 사라집니다
        finished += 1
        if finished % 200 == 0:
            # 인덱스를 중간 저장합니다. 끊겨도 여기까지는 --resume 으로 이어집니다.
            writer.flush_index()
        if finished % 50 == 0 or finished == len(tasks):
            rate = finished / max(1e-9, time.perf_counter() - started)
            left = (len(tasks) - finished) / max(1e-9, rate)
            print(f'  진행 {finished:,}/{len(tasks):,} 시스템 · '
                  f'{writer.count:,} 그래프 · 남은 시간 약 {left / 60:.1f}분 '
                  f'· 최근 {result["system_id"][:28]}', flush=True)

    stalled_systems = []
    if workers <= 1:
        for task in tasks:
            consume(process_system(task))
    else:
        # as_completed 대신 wait 를 씁니다. 워커 몇 개가 공유 파일시스템 I/O 에서
        # 블록되면 as_completed 는 영원히 기다립니다(실제로 4,045개 중 4개 때문에
        # 작업 전체가 12분 넘게 섰습니다). 일정 시간 아무 것도 안 끝나면 포기하고
        # 지금까지의 결과를 저장합니다. 남은 시스템은 --resume 으로 이어서 합니다.
        pool = ProcessPoolExecutor(max_workers=workers)
        futures = {pool.submit(process_system, t): t[0] for t in tasks}
        pending = set(futures)
        last_progress = time.perf_counter()
        while pending:
            completed, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if completed:
                last_progress = time.perf_counter()
            for future in completed:
                try:
                    consume(future.result())
                except Exception as exc:
                    status_counts['worker_error'] += 1
                    status_rows.append({'pose_id': '', 'system_id': futures[future],
                                        'status': 'worker_error',
                                        'error': f'{type(exc).__name__}: {exc}'[:300]})
            idle = time.perf_counter() - last_progress
            if pending and idle > args.stall_timeout:
                stalled_systems = sorted(futures[f] for f in pending)
                print(f'  정체: {idle / 60:.1f}분 동안 아무 시스템도 끝나지 않았습니다. '
                      f'{len(stalled_systems)}개를 남기고 저장합니다.', flush=True)
                for name in stalled_systems[:10]:
                    print(f'    남김: {name}', flush=True)
                for future in pending:
                    future.cancel()
                break
        pool.shutdown(wait=not stalled_systems, cancel_futures=True)
    done_handle.close()
    cache_total = writer.total_records
    writer.close()

    # ── 저장 ────────────────────────────────────────────────────────────────
    print('-' * 78, flush=True)
    print('[4/4] 저장', flush=True)
    mean = np.where(acc_n > 0, acc_sum / np.maximum(acc_n, 1), 0.0)
    var = np.where(acc_n > 1, acc_sq / np.maximum(acc_n, 1) - mean ** 2, 1.0)
    std = np.sqrt(np.maximum(var, 1e-12))
    std = np.where(std < 1e-6, 1.0, std)           # 상수 열은 1 로 두어 0 나눗셈을 막습니다
    scaler = {'columns': global_columns, 'mean': mean.tolist(), 'std': std.tolist(),
              'count': acc_n.tolist(), 'fitted_on': 'train',
              'note': 'train 포즈만으로 적합했습니다. val/test 통계를 쓰면 누수입니다.'}
    scaler_path = _guard_write(out_dir / 'feature_scaler.pkl')
    scaler_path.write_bytes(pickle.dumps(scaler, protocol=5))

    gb = load_src_module('graph_builder')
    write_json(out_dir / 'graph_spec.json', {
        'version': VERSION,
        'node_feature_names': list(gb.FEATURE_NAMES),
        'num_node_features': gb.NUM_FEATURES,
        'pocket_cutoff': pocket_cutoff,
        'max_pocket_atoms': options['max_pocket_atoms'],
        'edges_stored': False,
        'edge_note': '엣지는 저장하지 않습니다. 학습 때 좌표에서 inter/intra cutoff 로 만듭니다.',
        'record_keys': ['pose_id', 'system_id', 'model', 'seed', 'sample', 'split',
                        'x', 'pos', 'is_ligand', 'n_ligand', 'ligand_status',
                        'global', 'global_names', 'sc_rmsd'],
        'cache_format': backend,
        'cache_codec': f'zlib(level={cache.COMPRESS_LEVEL}) + pickle(protocol=5)',
        'global_feature_columns': global_columns,
        'global_feature_source': str(feature_parquet),
        'global_feature_note': '기존 XGBoost_based 의 consensus(41번)·confidence(08번) 결과를 '
                               '재계산 없이 가져왔습니다. 이름을 적은 열만 읽습니다.',
        'label_note': 'sc_rmsd 는 라벨입니다. 모델 입력에 넣지 마세요.',
    })

    fields = ('pose_id', 'system_id', 'model', 'seed', 'sample', 'split', 'status',
              'n_nodes', 'n_ligand_atoms', 'n_pocket_atoms', 'n_ligand_residues',
              'ligand_resnames', 'ligand_rule', 'ligand_status', 'mean_plddt', 'error')
    write_csv(out_dir / 'pose_status.csv', status_rows, fields)

    sizes = [r['n_nodes'] for r in status_rows if r.get('n_nodes')]
    ok = status_counts.get('ok', 0) + status_counts.get('ok_no_template', 0)
    # 남긴 시스템이 있으면 완료로 치지 않습니다.
    report = {
        'version': VERSION,
        'status': 'OK' if (ok == total_poses and not stalled_systems)
                  else 'CHECK_REQUIRED',
        'run_utc': datetime.now(timezone.utc).isoformat(),
        'scope': args.scope, 'resumed': bool(args.resume),
        'work_dir': str(work_dir), 'data_dir': str(data_dir),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'systems_processed': len(systems), 'poses_expected': total_poses,
        'graphs_written': writer.count,
        'cache_total_records': cache_total,
        'status_counts': dict(status_counts),
        'ligand_template_status': dict(ligand_counts),
        'ligand_rule_counts': dict(rule_counts),
        'stalled_systems': stalled_systems,
        'stalled_count': len(stalled_systems),
        'global_features': {'columns': global_columns, 'source': str(feature_parquet),
                            'joined': matched, 'missing': missing_rows},
        'node_counts': {
            'min': int(min(sizes)) if sizes else None,
            'mean': float(np.mean(sizes)) if sizes else None,
            'p95': float(np.percentile(sizes, 95)) if sizes else None,
            'max': int(max(sizes)) if sizes else None},
        'cache_path': str(writer.path),
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'gt_used': False,
        'limitations': [
            'ligand_status 가 element_only 인 포즈는 원자 순서를 템플릿에 맞추지 못했습니다. '
            '그래프는 만들었지만 화학 성질이 거친 추정값입니다.',
            'global feature 가 결측인 포즈는 NaN 으로 두었습니다. 0 으로 채우지 않았습니다.',
        ],
    }
    write_json(out_dir / 'extract_report.json', report)
    write_json(out_dir / 'RUN_COMPLETE.json', {
        'status': report['status'], 'graphs_written': writer.total_records,
        'systems_processed': len(systems), 'status_counts': dict(status_counts)})

    total_text = f'{cache_total:,}' if cache_total is not None else '알 수 없음(pt)'
    print(f'  그래프         : 이번 {writer.count:,} · 캐시 총 {total_text} '
          f'-> {writer.path}', flush=True)
    print(f'  상태           : {json.dumps(dict(status_counts), ensure_ascii=False)}', flush=True)
    print(f'  리간드 템플릿   : {json.dumps(dict(ligand_counts), ensure_ascii=False)}', flush=True)
    if stalled_systems:
        print(f'  남긴 시스템     : {len(stalled_systems)}개 '
              f'(--resume 으로 이어서 하세요)', flush=True)
    print(f'  리간드 판정규칙 : {json.dumps(dict(rule_counts), ensure_ascii=False)}'
          f'   (non_polymer 가 보이면 .smi 를 못 읽은 것입니다)', flush=True)
    if sizes:
        print(f'  노드 수        : 평균 {np.mean(sizes):.0f} · p95 {np.percentile(sizes, 95):.0f} '
              f'· 최대 {max(sizes)}', flush=True)
    print(f'  정규화 통계     : train 포즈로 적합 (열당 최대 {int(acc_n.max()) if acc_n.size else 0:,})',
          flush=True)
    print('=' * 78, flush=True)
    print(f'STATUS: {report["status"]}  ({report["elapsed_seconds"]}초)', flush=True)
    print('=' * 78, flush=True)
    code = 0 if report['status'] == 'OK' else 2
    if stalled_systems:
        # 막힌 워커가 살아 있으면 정상 종료가 또 멈춥니다. 저장은 다 끝났으므로
        # 인터프리터 정리를 기다리지 않고 바로 빠져나갑니다.
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(code)
    return code


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--data-dir', type=Path, default=None,
                        help='manifest.json 과 ligands/*.smi 를 찾을 루트. .cif 경로는 Step 1 표의 절대경로를 쓰므로 이 값으로 바뀌지 않습니다.')
    parser.add_argument('--feature-parquet', type=Path, default=None,
                        help='기존 feature 행렬. 생략하면 설정의 paths.feature_matrix_parquet')
    parser.add_argument('--scope', choices=('pilot', 'full'), default='pilot',
                        help='pilot=시스템 몇 개만(기본). 전체는 --scope full 을 명시해야 합니다.')
    parser.add_argument('--max-systems', type=int, default=None)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--cache-format', choices=('blobpack', 'lmdb', 'pt'), default=None)
    parser.add_argument('--map-size-gb', type=int, default=64,
                        help='LMDB 최대 크기(GB). 측정 기준 46만 포즈 = 약 3.7GB')
    parser.add_argument('--stall-timeout', type=float, default=900.0,
                        help='이 시간(초) 동안 아무 시스템도 안 끝나면 포기하고 '
                             '저장합니다. 남은 것은 --resume 으로 이어서 합니다.')
    parser.add_argument('--pose-timeout', type=float, default=None,
                        help='포즈 하나의 시간 상한(초). 0 이면 끔. 기본은 설정값(30).')
    parser.add_argument('--resume', action='store_true',
                        help='done_systems.txt 에 적힌 시스템을 건너뜁니다.')
    args = parser.parse_args()
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
