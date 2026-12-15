#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1 — 프로젝트 디렉터리 세팅 · 데이터 유효성 점검 · 누수 없는 Train/Val/Test 분할.

GNN 기반 pose selection scoring function 의 첫 단계입니다. 세 가지를 한 번에 합니다.

  1) WORK_DIR 안에 configs/ src/ pipeline/ out/ logs/ 구조 생성
  2) 라벨 CSV(sc_rmsd) 로드 → 컬럼 구조 · 시스템 수 · 시스템당 pose 수 · sc_rmsd 분포 점검
     + DATA_DIR 안 .cif / summary.json / ligands/*.smi / target.fasta 실제 경로 매핑 감사
  3) 포켓 클러스터(없으면 MMseqs2 Seq-ID 30%) 단위로 Train 80% / Val 10% / Test 10% 분할 고정

산출물은 전부 `out/prepare_splits/` 아래로 갑니다(기존 레포의 out/<종류>/ 방식과 같음).

[절대 규칙] DATA_DIR 은 읽기 전용입니다. 이 스크립트는 WORK_DIR 바깥에 어떤 파일도 만들지
않습니다. 모든 쓰기는 _guard_write() 를 통과해야 하며, DATA_DIR 하위 경로는 예외 없이 거부합니다.
임시 파일(TMPDIR)·캐시(XDG_CACHE_HOME)도 WORK_DIR 안으로 강제 재지정합니다.

경로 우선순위: CLI 인자 > 환경변수(SF_*) > configs/default_config.yaml > 스크립트 내장 후보.
명세서 값을 하드코딩하지 않고 후보를 순서대로 확인해 실제 존재하는 것을 쓰며, 무엇을 골랐고
무엇이 없었는지는 out/prepare_splits/step1_report.json 의 resolved_inputs 에 전부 남습니다.

실행 예:
    python prepare_splits.py                      # 기본(시스템 200개 경로 감사)
    python prepare_splits.py --audit-scope full   # 4,603 시스템 × 100 pose 전수 감사
    python prepare_splits.py --dry-run            # 점검만 하고 결과 파일은 쓰지 않음
    python prepare_splits.py --overwrite          # 기존 결과 덮어쓰기 허용

의존성: Python 3.10 + pandas + numpy 만 씁니다(서버 vina_gpu 환경에 이미 있음).
pyyaml 은 있으면 쓰고, 없으면 내장된 작은 YAML 파서로 설정을 읽습니다.
"""
import sys

sys.dont_write_bytecode = True

# 로그에 한글·기호를 쓰므로 출력 인코딩을 UTF-8 로 고정합니다(locale 이 C 여도 안전).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

import argparse
import csv
import hashlib
import json
import os
import re
import platform
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# ────────────────────────────────────────────────────────────────────────────
# 0. 경로 후보. 위에서부터 확인해서 처음 존재하는 것을 씁니다.
# ────────────────────────────────────────────────────────────────────────────

# 작업 루트. 이 파일은 <저장소>/GNN_based/pipeline/01_split/ 에 있으므로 세 단계 위입니다.
DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR', str(Path(__file__).resolve().parents[2])))

# 저장소 바깥을 가리키는 값은 환경변수로 받습니다(저장소 루트의 paths.env).
# 설정하지 않으면 `/__unset_...__` 가 되어 "그런 파일 없음" 으로 분명히 멈춥니다.
# 아래 후보 목록은 '어느 폴더/파일 이름을 찾아볼지'만 적습니다 — 루트는 변수에서 옵니다.
SOURCE_ROOT = os.environ.get('SF_SOURCE_ROOT', '/__unset_SF_SOURCE_ROOT__')
DISTILL_ROOT = os.environ.get('SF_DISTILL_ROOT', '/__unset_SF_DISTILL_ROOT__')


def _under(root, *tails):
    return [str(Path(root).joinpath(t)) for t in tails]


# 원시 데이터 루트(Read-Only). 명세서 값과 기존 파이프라인이 실제로 쓰는 값이 다릅니다.
DATA_DIR_CANDIDATES = [
    SOURCE_ROOT,                                       # 기존 코드가 실제로 쓰는 경로
    *_under(DISTILL_ROOT, 'distill_results'),          # 명세서에 적힌 경로
]

# 포즈 단위 라벨 CSV(sc_rmsd 보유).
LABEL_CSV_CANDIDATES = _under(
    DISTILL_ROOT,
    'data/results_common4603_v3_final.csv',
    'eval_results/results_common4603_v3final_qs_filtered.csv',
    'eval_results/results_common4603_v3_final.csv',
    'data/results_common4603_v3final_qs_filtered.csv',
)
LABEL_CSV_GLOBS = _under(
    DISTILL_ROOT,
    'data/results_common4603*.csv',
    'eval_results/results_common4603*.csv',
)

# 시스템 단위 메타데이터 CSV(포켓 클러스터 컬럼 보유).
META_CSV_CANDIDATES = _under(
    DISTILL_ROOT,
    'data/common_4603_summary.csv',
    'data/common4603_summary.csv',
)
META_CSV_GLOBS = _under(
    DISTILL_ROOT,
    'data/*4603*summary*.csv',
    'data/*metadata*.csv',
)

MMSEQS_BIN = os.environ.get('SF_MMSEQS_BIN', '/__unset_SF_MMSEQS_BIN__')

# ────────────────────────────────────────────────────────────────────────────
# 1. 데이터 세계의 상수
# ────────────────────────────────────────────────────────────────────────────

VERSION = 'prepare_splits_1.1.0'
OUT_NAME = 'prepare_splits'     # out/<여기>/ 아래에 산출물을 모읍니다.
# 단계 폴더 -> 산출물 폴더. Step 1 이 전체 뼈대를 한 번에 만들어 둡니다.
STAGE_DIRS = {
    '01_split': 'prepare_splits',
    '02_preprocess': 'extract_features',
    '03_train': 'train_gnn',
    '04_eval': 'evaluate_ranking',
}
MODELS = ('af3', 'bt2', 'of3', 'pt2')
SEEDS = tuple(range(1, 6))
SAMPLES = tuple(range(5))
EXPECTED_POSES = {(m, s, p) for m in MODELS for s in SEEDS for p in SAMPLES}  # 100개
EXPECTED_PER_SYSTEM = len(EXPECTED_POSES)
NEAR_NATIVE_THRESHOLD = 2.0   # near_native = sc_rmsd < 2.0 (이미 고정된 기준)
CLUSTER_COL = 'pocket_lddt__50__strong__component'

# CSV 컬럼 이름 흔들림 흡수. 왼쪽이 표준 이름, 오른쪽이 받아들일 별칭들.
COLUMN_ALIASES = {
    'system_id': ('system_id', 'target_id', 'system', 'target'),
    'model': ('model', 'model_name', 'method'),
    'seed': ('seed', 'seed_idx'),
    'sample': ('sample', 'sample_idx', 'sample_id'),
    'sc_rmsd': ('sc_rmsd', 'scrmsd', 'sc_rmsd_best'),
}
CLUSTER_COL_ALIASES = (
    CLUSTER_COL,
    'pocket_lddt__100__strong__component',
    'pocket_qcov__50__strong__component',
    'pocket_cluster', 'cluster', 'cluster_id',
)

STRUCTURE_SUBDIR = 'af3_msa'   # results/<complex>/af3_msa/<model>/seed_N/sample_M/
CIF_NAMES = ('model.cif', 'predictions.cif', 'ranked_0.cif')
SUMMARY_NAME = 'summary.json'


# ────────────────────────────────────────────────────────────────────────────
# 2. 쓰기 보호 — WORK_DIR 밖으로는 한 바이트도 나가지 않습니다.
# ────────────────────────────────────────────────────────────────────────────

_WRITE_ROOT = None          # setup_workspace() 가 채웁니다.
_READONLY_ROOTS = []        # DATA_DIR 등 절대 쓰면 안 되는 루트


def _register_roots(work_dir, readonly_dirs):
    """쓰기 허용 루트와 읽기 전용 루트를 등록합니다."""
    global _WRITE_ROOT, _READONLY_ROOTS
    _WRITE_ROOT = Path(os.path.abspath(work_dir))
    _READONLY_ROOTS = [Path(os.path.abspath(p)) for p in readonly_dirs if p]


def _guard_write(path):
    """쓰기 대상 경로를 검사합니다. WORK_DIR 밖이거나 읽기 전용 루트 안이면 거부."""
    if _WRITE_ROOT is None:
        raise RuntimeError('쓰기 루트가 등록되지 않았습니다(_register_roots 선행 필요).')
    p = Path(os.path.abspath(path))
    try:
        p.relative_to(_WRITE_ROOT)
    except ValueError:
        raise RuntimeError(f'WORK_DIR 밖으로 쓰려고 했습니다(거부): {p}') from None
    for ro in _READONLY_ROOTS:
        try:
            p.relative_to(ro)
        except ValueError:
            continue
        raise RuntimeError(f'읽기 전용 경로에 쓰려고 했습니다(거부): {p}')
    # 심볼릭 링크로 보호를 우회하지 못하게 중간 경로를 확인합니다.
    cur = _WRITE_ROOT
    for part in p.relative_to(_WRITE_ROOT).parts:
        cur = cur / part
        if cur.is_symlink():
            raise RuntimeError(f'출력 경로에 심볼릭 링크가 있습니다(거부): {cur}')
    return p


def safe_mkdir(path):
    """보호를 통과한 경로에만 디렉터리를 만듭니다."""
    p = _guard_write(path)
    p.mkdir(parents=True, exist_ok=True)
    if not p.is_dir():
        raise RuntimeError(f'디렉터리가 아닙니다: {p}')
    return p


def write_text(path, text, overwrite):
    """텍스트 파일 저장. overwrite=False 면 기존 파일을 덮어쓰지 않습니다."""
    p = _guard_write(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f'기존 파일을 덮어쓰지 않습니다(--overwrite 로 허용): {p}')
    p.write_text(text, encoding='utf-8')
    return p


def write_json(path, value, overwrite=True):
    """JSON 저장. numpy 스칼라는 _jsonable() 로 미리 변환해서 넣습니다."""
    return write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n', overwrite)


def write_csv(path, rows, fields, overwrite):
    """CSV 저장."""
    p = _guard_write(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f'기존 파일을 덮어쓰지 않습니다(--overwrite 로 허용): {p}')
    with p.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return p


def _jsonable(value):
    """numpy/pandas 스칼라를 순수 파이썬 값으로 바꿉니다."""
    import numpy as np
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return None if (f != f or f in (float('inf'), float('-inf'))) else f
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (value != value or value in (float('inf'), float('-inf'))):
        return None
    return value


def fingerprint(path):
    """입력 파일의 크기·수정 시각을 기록합니다(읽는 중 변경 감지용)."""
    info = Path(path).stat()
    return {'path': str(path), 'size_bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}


def hkey(text, seed):
    """결정적 해시 키. 같은 seed 면 몇 번 돌려도 같은 순서가 나옵니다."""
    return int(hashlib.sha1(f'{text}|{seed}'.encode()).hexdigest(), 16)


# ────────────────────────────────────────────────────────────────────────────
# 3. 디렉터리 세팅
# ────────────────────────────────────────────────────────────────────────────

SUBDIRS = (('configs', 'src', 'pipeline', 'out', 'logs', 'tmp', 'cache')
           + tuple(f'out/{v}' for v in STAGE_DIRS.values())
           + tuple(f'logs/{k}' for k in STAGE_DIRS))


def setup_workspace(work_dir, data_dir_candidates):
    """WORK_DIR 구조를 만들고 임시 파일·캐시를 WORK_DIR 안으로 묶습니다."""
    work_dir = Path(os.path.abspath(work_dir))
    _register_roots(work_dir, data_dir_candidates)
    if not work_dir.exists():
        work_dir.mkdir(parents=True)
    created = []
    for name in SUBDIRS:
        target = work_dir / name
        existed = target.is_dir()
        safe_mkdir(target)
        if not existed:
            created.append(name)
    # 어떤 라이브러리도 홈 디렉터리나 DATA_DIR 에 임시 파일을 쓰지 않도록 묶습니다.
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(work_dir / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(work_dir / 'cache')
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    return work_dir, created


# ────────────────────────────────────────────────────────────────────────────
# 4. 입력 경로 해석
# ────────────────────────────────────────────────────────────────────────────

def _mini_yaml(text):
    """pyyaml 이 없을 때 쓰는 작은 YAML 파서.

    지원 범위를 일부러 좁게 잡았습니다: 주석, 중첩 매핑(들여쓰기), 스칼라,
    '- ' 로 시작하는 스칼라 목록. 앵커·복합 키·여러 줄 문자열은 지원하지 않습니다.
    configs/default_config.yaml 은 이 범위 안에서만 씁니다.
    """
    def scalar(token):
        token = token.strip()
        if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
            return token[1:-1]
        low = token.lower()
        if low in ('null', '~', ''):
            return None
        if low in ('true', 'yes'):
            return True
        if low in ('false', 'no'):
            return False
        try:
            return int(token)
        except ValueError:
            pass
        try:
            return float(token)
        except ValueError:
            return token

    root = {}
    # stack: (들여쓰기 칸수, 그 깊이의 매핑)
    stack = [(-1, root)]
    last_key_owner = None   # 직전에 만든 'key:' 의 (부모 매핑, 키) — 목록을 붙일 자리
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].rstrip() if not raw.lstrip().startswith('#') else ''
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(' '))
        body = line.strip()

        if body.startswith('- '):
            if last_key_owner is None:
                raise ValueError(f'목록의 소속 키를 찾을 수 없습니다: {raw!r}')
            owner, key = last_key_owner
            if not isinstance(owner.get(key), list):
                owner[key] = []
            owner[key].append(scalar(body[2:]))
            continue

        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f'들여쓰기를 해석하지 못했습니다: {raw!r}')
        parent = stack[-1][1]

        if ':' not in body:
            raise ValueError(f'매핑이 아닌 줄입니다: {raw!r}')
        key, _, rest = body.partition(':')
        key = key.strip()
        if rest.strip() == '':
            child = {}
            parent[key] = child
            stack.append((indent, child))
            last_key_owner = (parent, key)
        else:
            parent[key] = scalar(rest)
            last_key_owner = (parent, key)
    return root


_VAR_RE = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')


def _expand_vars(value, extra):
    """설정값 안의 ${VAR} 를 환경변수로 바꿉니다.

    왜 필요한가
        이 저장소는 공개됩니다. 설정 파일에 절대경로를 박으면 기관의 데이터 배치가
        그대로 드러나고, 다른 사람 기계에서는 어차피 맞지 않습니다. 그래서 바깥을
        가리키는 값은 ${SF_...} 로 적고 여기서 환경변수로 채웁니다.

        설정하지 않은 변수는 오류를 내지 않고 `/__unset_<이름>__` 로 남깁니다.
        그 값이 실제로 쓰일 때 "그런 파일 없음" 으로 멈추고, 메시지에 변수 이름이
        그대로 보입니다. 쓰이지도 않는 변수 때문에 설정 읽기가 막히지는 않습니다.
    """
    if isinstance(value, str):
        return _VAR_RE.sub(
            lambda m: os.environ.get(m.group(1),
                                     extra.get(m.group(1), '/__unset_%s__' % m.group(1))),
            value)
    if isinstance(value, dict):
        return {k: _expand_vars(v, extra) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_vars(v, extra) for v in value]
    return value


def _load_config_file(path):
    """설정 파일 하나를 읽습니다. .json 은 json, .yaml 은 pyyaml 또는 내장 파서."""
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    if path.suffix.lower() == '.json':
        data = json.loads(text) or {}
    else:
        try:
            import yaml           # 있으면 씁니다.
            data = yaml.safe_load(text) or {}
        except ImportError:
            data = _mini_yaml(text)
    # 설정 파일 자신의 위치에서 저장소 안쪽 경로를 유도합니다.
    # <저장소>/GNN_based/configs/<이 파일>  ->  parents[1]=GNN_based, parents[2]=저장소
    extra = {'SF_WORK_DIR': str(path.resolve().parents[1]),
             'SF_PROJECT_ROOT': str(path.resolve().parents[2])}
    return _expand_vars(data, extra)


def _deep_merge(base, over):
    """over 가 base 를 덮어씁니다. 매핑은 재귀 병합, 그 외는 통째로 교체."""
    out = dict(base)
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path, _seen=None):
    """설정 파일을 읽습니다. `extends: <파일>` 이 있으면 그 파일 위에 얹습니다.

    실험별 config(gat_hybrid.yaml 등)가 공통 경로·분할 설정을 복사하지 않고
    default_config.yaml 을 상속하도록 하기 위한 장치입니다. 상대 경로는 그 설정
    파일이 있는 폴더 기준입니다. 순환 상속은 막습니다.
    """
    path = Path(os.path.abspath(path))
    _seen = _seen or []
    if path in _seen:
        raise ValueError(f'설정 상속이 순환합니다: {" -> ".join(str(p) for p in _seen + [path])}')
    if len(_seen) >= 8:
        raise ValueError('설정 상속이 너무 깊습니다(8단계 초과).')
    data = _load_config_file(path)
    parent_ref = data.pop('extends', None)
    if not parent_ref:
        return data
    parent_path = Path(parent_ref)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    if not parent_path.is_file():
        raise FileNotFoundError(f'상속할 설정 파일이 없습니다: {parent_path} (from {path})')
    return _deep_merge(load_config(parent_path, _seen + [path]), data)


def config_get(config, *keys, default=None):
    """중첩 설정에서 값 하나를 꺼냅니다. 없거나 null 이면 default."""
    node = config
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return default if node is None else node


def pick_existing(candidates, globs=(), kind='file'):
    """후보를 순서대로 확인해서 처음 존재하는 것을 돌려줍니다. 시도 기록도 같이."""
    tried = []
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        ok = p.is_dir() if kind == 'dir' else p.is_file()
        tried.append({'path': str(p), 'exists': ok})
        if ok:
            return p, tried
    import glob as globmod
    for pattern in globs:
        hits = sorted(globmod.glob(pattern))
        tried.append({'glob': pattern, 'hits': hits[:10]})
        for hit in hits:
            p = Path(hit)
            if (p.is_dir() if kind == 'dir' else p.is_file()):
                return p, tried
    return None, tried


def resolve_inputs(args):
    """DATA_DIR · 라벨 CSV · 메타 CSV 를 찾습니다.

    우선순위: CLI 인자 > 환경변수(SF_*) > 설정 파일(configs/) > 스크립트 내장 후보.
    """
    config = getattr(args, 'config_values', {}) or {}
    resolved = {}

    def chain(cli, env_key, config_key, builtin):
        out = []
        if cli:
            out.append(str(cli))
        env = os.environ.get(env_key)
        if env:
            out.append(env)
        from_config = config_get(config, 'paths', config_key)
        if from_config:
            out.append(str(from_config))
        return out + list(builtin)

    data_dir, data_tried = pick_existing(
        chain(args.data_dir, 'SF_DATA_DIR', 'data_dir', DATA_DIR_CANDIDATES), kind='dir')
    resolved['data_dir'] = data_dir
    resolved['data_dir_tried'] = data_tried

    label_csv, label_tried = pick_existing(
        chain(args.label_csv, 'SF_LABEL_CSV', 'label_csv', LABEL_CSV_CANDIDATES),
        LABEL_CSV_GLOBS)
    resolved['label_csv'] = label_csv
    resolved['label_csv_tried'] = label_tried

    meta_csv, meta_tried = pick_existing(
        chain(args.meta_csv, 'SF_META_CSV', 'meta_csv', META_CSV_CANDIDATES), META_CSV_GLOBS)
    resolved['meta_csv'] = meta_csv
    resolved['meta_csv_tried'] = meta_tried

    # 교차 대조용 두 번째 라벨 CSV. 명시했을 때만 씁니다(내장 후보 없음).
    cross_csv, cross_tried = pick_existing(
        chain(args.cross_check_label_csv, 'SF_CROSS_LABEL_CSV', 'cross_check_label_csv', []))
    if cross_csv is not None and label_csv is not None and \
            os.path.abspath(cross_csv) == os.path.abspath(label_csv):
        cross_tried.append({'note': '대조 CSV 가 기본 라벨 CSV 와 같아 건너뜁니다.'})
        cross_csv = None
    resolved['cross_check_label_csv'] = cross_csv
    resolved['cross_check_label_csv_tried'] = cross_tried
    return resolved


def resolve_columns(columns):
    """CSV 실제 컬럼에서 표준 키 컬럼을 찾습니다. 없으면 None."""
    lower = {c.lower(): c for c in columns}
    found = {}
    for standard, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lower:
                found[standard] = lower[alias.lower()]
                break
        else:
            found[standard] = None
    return found


# ────────────────────────────────────────────────────────────────────────────
# 5. 라벨 CSV 점검
# ────────────────────────────────────────────────────────────────────────────

def inspect_labels(label_csv, args):
    """라벨 CSV 를 읽어 구조·시스템 수·pose 완결성·sc_rmsd 분포를 점검합니다."""
    import numpy as np
    import pandas as pd

    df = pd.read_csv(label_csv, low_memory=False)
    colmap = resolve_columns(df.columns)
    missing = [k for k, v in colmap.items() if v is None]
    if colmap['system_id'] is None:
        raise ValueError(f'라벨 CSV 에서 system_id 열을 찾지 못했습니다. 실제 열: {list(df.columns)[:40]}')
    if colmap['sc_rmsd'] is None:
        raise ValueError(f'라벨 CSV 에서 sc_rmsd 열을 찾지 못했습니다. 실제 열: {list(df.columns)[:40]}')

    # 표준 이름으로 정규화한 사본을 만듭니다(원본 CSV 는 건드리지 않습니다).
    keep = {v: k for k, v in colmap.items() if v is not None}
    work = df[list(keep)].rename(columns=keep).copy()
    work['system_id'] = work['system_id'].astype(str)
    if 'model' in work:
        work['model'] = work['model'].astype(str)
    for key in ('seed', 'sample'):
        if key in work:
            work[key] = pd.to_numeric(work[key], errors='coerce')
    work['sc_rmsd'] = pd.to_numeric(work['sc_rmsd'], errors='coerce')

    systems = sorted(work['system_id'].unique())
    per_system = work.groupby('system_id', sort=False)
    counts = per_system.size()

    # pose 완결성: 100개 기준. 키 열이 다 있으면 (model, seed, sample) 조합으로 정확히 셉니다.
    have_keys = all(k in work for k in ('model', 'seed', 'sample'))
    completeness = {}
    if have_keys:
        valid = work.dropna(subset=['seed', 'sample']).copy()
        valid['seed'] = valid['seed'].astype(int)
        valid['sample'] = valid['sample'].astype(int)
        combos = defaultdict(set)
        for sid, m, s, p in zip(valid['system_id'], valid['model'], valid['seed'], valid['sample']):
            if (m, s, p) in EXPECTED_POSES:
                combos[sid].add((m, s, p))
        completeness = {sid: len(combos.get(sid, ())) for sid in systems}
        dup_rows = int(len(valid) - sum(len(v) for v in combos.values()))
    else:
        completeness = {sid: int(counts.get(sid, 0)) for sid in systems}
        dup_rows = None

    complete_systems = [s for s in systems if completeness[s] == EXPECTED_PER_SYSTEM]
    incomplete = {s: completeness[s] for s in systems if completeness[s] != EXPECTED_PER_SYSTEM}

    # sc_rmsd 분포와 near-native 비율.
    vals = work['sc_rmsd'].to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    near = per_system['sc_rmsd'].apply(lambda s: int((s < NEAR_NATIVE_THRESHOLD).sum()))
    labeled = per_system['sc_rmsd'].apply(lambda s: int(s.notna().sum()))
    best = per_system['sc_rmsd'].min()

    stats = {
        'rows': int(len(df)),
        'columns': list(df.columns),
        'n_columns': int(len(df.columns)),
        'column_mapping': colmap,
        'missing_standard_columns': missing,
        'n_systems': len(systems),
        'poses_per_system_mode': int(counts.mode().iloc[0]) if len(counts) else 0,
        'systems_with_100_poses': len(complete_systems),
        'systems_incomplete': len(incomplete),
        'incomplete_examples': dict(sorted(incomplete.items())[:20]),
        'duplicate_pose_rows': dup_rows,
        'sc_rmsd_labeled': int(np.isfinite(vals).sum()),
        'sc_rmsd_missing': int(len(vals) - np.isfinite(vals).sum()),
        'sc_rmsd_min': float(finite.min()) if finite.size else None,
        'sc_rmsd_p25': float(np.percentile(finite, 25)) if finite.size else None,
        'sc_rmsd_median': float(np.median(finite)) if finite.size else None,
        'sc_rmsd_mean': float(finite.mean()) if finite.size else None,
        'sc_rmsd_p75': float(np.percentile(finite, 75)) if finite.size else None,
        'sc_rmsd_p95': float(np.percentile(finite, 95)) if finite.size else None,
        'sc_rmsd_max': float(finite.max()) if finite.size else None,
        'near_native_threshold': NEAR_NATIVE_THRESHOLD,
        'near_native_poses': int((finite < NEAR_NATIVE_THRESHOLD).sum()) if finite.size else 0,
        'near_native_pose_rate': float((finite < NEAR_NATIVE_THRESHOLD).mean()) if finite.size else 0.0,
        'systems_with_any_near_native': int((near > 0).sum()),
        'systems_with_no_near_native': int((near == 0).sum()),
        # 라벨이 한 포즈도 없는 시스템. 학습도 평가도 불가능하므로 따로 셉니다.
        'systems_with_any_label': int((labeled > 0).sum()),
        'systems_fully_unlabeled': int((labeled == 0).sum()),
    }
    # oracle Top-1 = 어떤 스코어링 함수도 넘을 수 없는 상한. 분모가 둘이라 이름을 나눕니다.
    #   all_systems     : 전체 시스템 기준. 라벨 없는 시스템은 실패로 칩니다(보수적).
    #   labeled_systems : 라벨이 하나라도 있는 시스템만. 실제로 평가 가능한 모집단입니다.
    n_sys = stats['n_systems']
    n_labeled_sys = stats['systems_with_any_label']
    stats['oracle_top1_all_systems'] = (
        round(stats['systems_with_any_near_native'] / n_sys, 6) if n_sys else None)
    stats['oracle_top1_labeled_systems'] = (
        round(stats['systems_with_any_near_native'] / n_labeled_sys, 6)
        if n_labeled_sys else None)

    system_rows = []
    for sid in systems:
        b = best.get(sid)
        system_rows.append({
            'system_id': sid,
            'n_poses': int(counts.get(sid, 0)),
            'n_valid_pose_keys': int(completeness[sid]),
            'n_labeled': int(labeled.get(sid, 0)),
            'n_near_native': int(near.get(sid, 0)),
            'best_sc_rmsd': ('' if b is None or b != b else round(float(b), 4)),
        })
    return work, systems, system_rows, stats


# ────────────────────────────────────────────────────────────────────────────
# 6. DATA_DIR 경로 매핑 감사 (멀티프로세싱)
# ────────────────────────────────────────────────────────────────────────────

def _read_manifest(system_dir):
    """manifest.json 에서 복합체 폴더 이름 재료(sto + ligand_ccd)를 읽습니다."""
    path = system_dir / 'manifest.json'
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _complex_dir(system_dir, manifest):
    """results/ 아래 복합체 폴더를 찾습니다. manifest 조합 우선, 없으면 폴더 탐색."""
    results = system_dir / 'results'
    if manifest:
        sto, lig = manifest.get('sto'), manifest.get('ligand_ccd')
        if sto and lig:
            cand = results / f'{sto}+{lig}'
            if cand.is_dir():
                return cand, 'manifest'
    if results.is_dir():
        subs = sorted(p for p in results.iterdir() if p.is_dir())
        if subs:
            return subs[0], 'scan'
    return None, 'missing'


def _pose_base_dirs(complex_dir, model, seed, sample):
    """pose 디렉터리 후보. af3_msa 중간 폴더가 있는 배치와 없는 배치를 모두 봅니다."""
    tail = Path(model) / f'seed_{seed}' / f'sample_{sample}'
    return [complex_dir / STRUCTURE_SUBDIR / tail, complex_dir / tail]


def _find_cif(base):
    """pose 디렉터리에서 .cif 파일 하나를 찾습니다."""
    for name in CIF_NAMES:
        p = base / name
        if p.is_file():
            return p
    if base.is_dir():
        for p in sorted(base.glob('*.cif')):
            return p
    return None


def audit_system(task):
    """시스템 하나의 파일 구조를 읽기 전용으로 점검합니다(워커 프로세스에서 실행)."""
    system_id, data_dir_str, expect_ccd, pose_check = task
    data_dir = Path(data_dir_str)
    system_dir = data_dir / system_id
    row = {
        'system_id': system_id,
        'system_dir_exists': system_dir.is_dir(),
        'has_manifest': False, 'has_fasta': False,
        'complex_dir': '', 'complex_dir_source': 'missing',
        'ligand_ccd': '', 'smi_path': '', 'has_smi': False, 'smi_matches_ccd': False,
        'n_cif_found': 0, 'n_summary_found': 0, 'n_pose_dirs_missing': 0,
        'missing_examples': '', 'status': 'ok', 'error': '',
    }
    if not row['system_dir_exists']:
        row['status'] = 'system_dir_missing'
        return row

    row['has_fasta'] = (system_dir / 'target.fasta').is_file()
    manifest = _read_manifest(system_dir)
    row['has_manifest'] = manifest is not None

    ccd = (manifest or {}).get('ligand_ccd') or expect_ccd or ''
    row['ligand_ccd'] = str(ccd)
    lig_dir = system_dir / 'ligands'
    if ccd:
        smi = lig_dir / f'{ccd}.smi'
        if smi.is_file():
            row['has_smi'] = True
            row['smi_matches_ccd'] = True
            row['smi_path'] = str(smi)
    if not row['has_smi'] and lig_dir.is_dir():
        found = sorted(lig_dir.glob('*.smi'))
        if found:
            row['has_smi'] = True
            row['smi_path'] = str(found[0])

    complex_dir, source = _complex_dir(system_dir, manifest)
    row['complex_dir_source'] = source
    if complex_dir is None:
        row['status'] = 'complex_dir_missing'
        return row
    row['complex_dir'] = str(complex_dir)

    if not pose_check:
        return row

    missing = []
    for model in MODELS:
        for seed in SEEDS:
            for sample in SAMPLES:
                base = next((b for b in _pose_base_dirs(complex_dir, model, seed, sample)
                             if b.is_dir()), None)
                if base is None:
                    row['n_pose_dirs_missing'] += 1
                    if len(missing) < 5:
                        missing.append(f'{model}/seed_{seed}/sample_{sample}')
                    continue
                if _find_cif(base) is not None:
                    row['n_cif_found'] += 1
                elif len(missing) < 5:
                    missing.append(f'{model}/seed_{seed}/sample_{sample}:no_cif')
                if (base / SUMMARY_NAME).is_file():
                    row['n_summary_found'] += 1
    row['missing_examples'] = ';'.join(missing)
    if row['n_cif_found'] != EXPECTED_PER_SYSTEM:
        row['status'] = 'incomplete_poses'
    elif row['n_summary_found'] != EXPECTED_PER_SYSTEM:
        row['status'] = 'missing_summary'
    return row


def probe_layout(task):
    """시스템 하나의 복합체 폴더·경로 접두·CIF 파일명을 한 번만 확인합니다.

    pose 460k개마다 파일을 뒤지지 않고, 시스템마다 대표 pose 하나만 보고 규칙을 얻습니다.
    그 규칙으로 나머지 99개 경로를 조립합니다(파일 존재 확인은 감사 단계의 몫).
    """
    system_id, data_dir_str = task
    system_dir = Path(data_dir_str) / system_id
    out = {'system_id': system_id, 'complex_dir': '', 'prefix': '',
           'cif_name': '', 'status': 'ok'}
    if not system_dir.is_dir():
        out['status'] = 'system_dir_missing'
        return out
    complex_dir, _ = _complex_dir(system_dir, _read_manifest(system_dir))
    if complex_dir is None:
        out['status'] = 'complex_dir_missing'
        return out
    out['complex_dir'] = str(complex_dir)
    # 대표 pose 하나가 비어 있을 수 있으므로 찾을 때까지 조합을 넘깁니다.
    # 정상 시스템은 첫 번째에서 끝나고, 망가진 시스템만 최대 100번 봅니다.
    for model in MODELS:
        for seed in SEEDS:
            for sample in SAMPLES:
                for index, base in enumerate(_pose_base_dirs(complex_dir, model, seed, sample)):
                    if not base.is_dir():
                        continue
                    cif = _find_cif(base)
                    if cif is None:
                        continue
                    out['prefix'] = STRUCTURE_SUBDIR if index == 0 else ''
                    out['cif_name'] = cif.name
                    if (model, seed, sample) != (MODELS[0], SEEDS[0], SAMPLES[0]):
                        out['status'] = 'ok_fallback_probe'
                    return out
    out['status'] = 'pose_dir_missing'
    return out


def resolve_layouts(systems, data_dir, workers):
    """모든 시스템의 pose 경로 규칙을 병렬로 확인합니다."""
    if data_dir is None:
        return {}, {'skipped': True, 'reason': 'DATA_DIR 이 없어 pose 경로를 만들지 않았습니다.'}
    started = time.perf_counter()
    tasks = [(s, str(data_dir)) for s in systems]
    rows = []
    if max(1, workers) == 1:
        rows = [probe_layout(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for fut in as_completed([pool.submit(probe_layout, t) for t in tasks]):
                try:
                    rows.append(fut.result())
                except Exception as exc:
                    rows.append({'system_id': '', 'complex_dir': '', 'prefix': '',
                                 'cif_name': '', 'status': f'error:{type(exc).__name__}'})
    layouts = {r['system_id']: r for r in rows if r['system_id']}
    counts = Counter(r['status'] for r in rows)
    summary = {'skipped': False, 'systems': len(layouts),
               'status_counts': dict(counts),
               'cif_names': dict(Counter(r['cif_name'] for r in rows if r['cif_name'])),
               'prefixes': dict(Counter(r['prefix'] for r in rows if r['status'] == 'ok')),
               'elapsed_seconds': round(time.perf_counter() - started, 2)}
    return layouts, summary


def run_audit(systems, data_dir, ccd_map, args):
    """시스템 목록의 경로 매핑을 병렬로 감사합니다."""
    if data_dir is None:
        return [], {'skipped': True, 'reason': 'DATA_DIR 을 찾지 못해 파일 감사를 건너뛰었습니다.'}

    if args.audit_scope == 'none':
        return [], {'skipped': True, 'reason': '--audit-scope none'}
    if args.audit_scope == 'full':
        targets = list(systems)
    else:
        n = min(args.audit_sample, len(systems))
        # 결정적 표본: 해시 순서로 앞에서 n개.
        targets = sorted(systems, key=lambda s: hkey(s, args.seed))[:n]

    pose_check = args.audit_scope != 'light'
    tasks = [(s, str(data_dir), ccd_map.get(s, ''), pose_check) for s in targets]
    rows = []
    started = time.perf_counter()
    workers = max(1, args.audit_workers)
    if workers == 1:
        for i, task in enumerate(tasks, 1):
            rows.append(audit_system(task))
            if i % 200 == 0:
                print(f'  감사 진행: {i}/{len(tasks)}', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(audit_system, t): t[0] for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    rows.append(fut.result())
                except Exception as exc:          # 워커 하나가 죽어도 전체는 계속합니다.
                    rows.append({'system_id': futures[fut], 'status': 'audit_error',
                                 'error': f'{type(exc).__name__}: {exc}',
                                 'system_dir_exists': False, 'has_manifest': False,
                                 'has_fasta': False, 'complex_dir': '',
                                 'complex_dir_source': 'error', 'ligand_ccd': '',
                                 'smi_path': '', 'has_smi': False, 'smi_matches_ccd': False,
                                 'n_cif_found': 0, 'n_summary_found': 0,
                                 'n_pose_dirs_missing': 0, 'missing_examples': ''})
                if i % 200 == 0:
                    print(f'  감사 진행: {i}/{len(tasks)}', flush=True)
    rows.sort(key=lambda r: r['system_id'])

    status_counts = Counter(r['status'] for r in rows)
    summary = {
        'skipped': False,
        'scope': args.audit_scope,
        'systems_audited': len(rows),
        'pose_files_checked': pose_check,
        'status_counts': dict(status_counts),
        'systems_ok': status_counts.get('ok', 0),
        'systems_with_fasta': sum(1 for r in rows if r['has_fasta']),
        'systems_with_manifest': sum(1 for r in rows if r['has_manifest']),
        'systems_with_smi': sum(1 for r in rows if r['has_smi']),
        'systems_with_ccd_matched_smi': sum(1 for r in rows if r['smi_matches_ccd']),
        'total_cif_found': sum(r['n_cif_found'] for r in rows),
        'total_summary_found': sum(r['n_summary_found'] for r in rows),
        'expected_cif': len(rows) * EXPECTED_PER_SYSTEM if pose_check else 0,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'problem_examples': [r for r in rows if r['status'] != 'ok'][:20],
    }
    return rows, summary


# ────────────────────────────────────────────────────────────────────────────
# 7. 그룹 키 — 포켓 클러스터 우선, 없으면 MMseqs2
# ────────────────────────────────────────────────────────────────────────────

def groups_from_metadata(systems, meta_csv, label_df, args):
    """메타 CSV(또는 라벨 CSV)의 클러스터 컬럼으로 그룹 키를 만듭니다."""
    import pandas as pd

    source, column, table = None, None, None
    if meta_csv is not None:
        meta = pd.read_csv(meta_csv, low_memory=False)
        col = next((c for c in CLUSTER_COL_ALIASES if c in meta.columns), None)
        if col and 'system_id' in meta.columns:
            source, column, table = str(meta_csv), col, meta
    if column is None and label_df is not None:
        col = next((c for c in CLUSTER_COL_ALIASES if c in label_df.columns), None)
        if col:
            source, column, table = 'label_csv', col, label_df
    if column is None:
        return None, {'available': False,
                      'reason': f'클러스터 컬럼({CLUSTER_COL} 등)을 메타/라벨 CSV 에서 찾지 못했습니다.'}

    table = table[['system_id', column]].copy()
    table['system_id'] = table['system_id'].astype(str)
    table = table.drop_duplicates(subset='system_id')
    mapping = dict(zip(table['system_id'], table[column].astype(str)))

    groups, fallback = {}, 0
    for sid in systems:
        value = mapping.get(sid)
        if value is None or value in ('', 'nan', 'None'):
            # 클러스터를 모르는 시스템은 자기 자신을 그룹으로 둡니다(다른 시스템과 섞이지 않음).
            groups[sid] = f'__singleton__{sid}'
            fallback += 1
        else:
            groups[sid] = f'cluster::{value}'
    info = {'available': True, 'method': 'pocket_cluster', 'source': source,
            'column': column, 'systems_without_cluster': fallback,
            'n_groups': len(set(groups.values()))}
    return groups, info


def groups_from_mmseqs(systems, data_dir, work_dir, args):
    """target.fasta 를 모아 MMseqs2 로 Seq-ID 30% 클러스터링합니다(대체 경로)."""
    info = {'available': False, 'method': 'mmseqs2'}
    if data_dir is None:
        info['reason'] = 'DATA_DIR 이 없어 FASTA 를 모을 수 없습니다.'
        return None, info
    mmseqs = Path(args.mmseqs_bin)
    if not (mmseqs.is_file() and os.access(mmseqs, os.X_OK)):
        found = shutil.which('mmseqs')
        if not found:
            info['reason'] = f'mmseqs 실행 파일을 찾지 못했습니다: {mmseqs}'
            return None, info
        mmseqs = Path(found)

    mm_dir = safe_mkdir(work_dir / 'splits' / 'mmseqs')
    combined = _guard_write(mm_dir / 'all_targets.fasta')
    n_seq, n_sys = 0, 0
    with combined.open('w', encoding='utf-8') as out:
        for sid in systems:
            fasta = data_dir / sid / 'target.fasta'
            if not fasta.is_file():
                continue
            n_sys += 1
            idx = 0
            try:
                text = fasta.read_text(encoding='utf-8', errors='replace')
            except OSError:
                continue
            for block in text.split('>'):
                block = block.strip()
                if not block:
                    continue
                lines = block.splitlines()
                seq = ''.join(l.strip() for l in lines[1:] if l.strip())
                if not seq:
                    continue
                # 헤더에 system_id 를 심어서 클러스터 결과를 시스템으로 되돌립니다.
                out.write(f'>{sid}|chain{idx}\n{seq}\n')
                idx += 1
                n_seq += 1
    info.update({'fasta_systems': n_sys, 'fasta_sequences': n_seq,
                 'combined_fasta': str(combined)})
    if n_seq == 0:
        info['reason'] = 'target.fasta 에서 서열을 하나도 모으지 못했습니다.'
        return None, info

    prefix = _guard_write(mm_dir / 'clu')
    tmp = safe_mkdir(mm_dir / 'tmp')
    cmd = [str(mmseqs), 'easy-cluster', str(combined), str(prefix), str(tmp),
           '--min-seq-id', str(args.min_seq_id), '-c', str(args.coverage),
           '--cov-mode', '1', '--threads', str(max(1, args.audit_workers))]
    info['command'] = ' '.join(cmd)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    info['returncode'] = proc.returncode
    info['stderr_tail'] = proc.stderr[-2000:] if proc.stderr else ''
    if proc.returncode != 0:
        info['reason'] = 'mmseqs easy-cluster 가 실패했습니다(stderr_tail 참고).'
        return None, info

    tsv = Path(str(prefix) + '_cluster.tsv')
    if not tsv.is_file():
        info['reason'] = f'클러스터 결과 파일이 없습니다: {tsv}'
        return None, info

    # 같은 대표서열을 공유하는 시스템들을 union-find 로 한 그룹으로 묶습니다.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for sid in systems:
        find(sid)
    rep_owner = {}
    with tsv.open(encoding='utf-8') as handle:
        for line in handle:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 2:
                continue
            rep, member = parts[0], parts[1]
            msys = member.split('|', 1)[0]
            if msys not in parent:
                continue
            if rep in rep_owner:
                union(rep_owner[rep], msys)
            else:
                rep_owner[rep] = msys
    groups = {sid: f'seqclu::{find(sid)}' for sid in systems}
    info.update({'available': True, 'n_groups': len(set(groups.values())),
                 'min_seq_id': args.min_seq_id, 'coverage': args.coverage,
                 'cluster_tsv': str(tsv)})
    return groups, info


# ────────────────────────────────────────────────────────────────────────────
# 8. 분할
# ────────────────────────────────────────────────────────────────────────────

def make_split(systems, groups, args):
    """그룹(클러스터) 단위로 Train/Val/Test 를 결정적으로 나눕니다.

    같은 그룹이 두 분할에 걸치지 않습니다. 같은 시스템의 100 pose 는 시스템이 그룹에
    속하므로 자동으로 한쪽에만 들어갑니다.
    """
    members = defaultdict(list)
    for sid in systems:
        members[groups[sid]].append(sid)

    order = sorted(members, key=lambda g: hkey(g, args.seed))
    total = len(systems)
    target_test = int(round(args.test_frac * total))
    target_val = int(round(args.val_frac * total))

    assign, acc = {}, Counter()
    # test → val 순서로 목표치를 채우고 나머지는 전부 train.
    # 1차: 남은 목표치를 넘기지 않는 그룹만 담아 오버슈트를 줄입니다.
    # 2차: 그래도 모자라면 크기를 따지지 않고 채웁니다(목표 미달 방지).
    for split, target in (('test', target_test), ('val', target_val)):
        for strict in (True, False):
            for g in order:
                if g in assign or acc[split] >= target:
                    continue
                size = len(members[g])
                if strict and acc[split] + size > target:
                    continue
                assign[g] = split
                acc[split] += size
    for g in order:
        assign.setdefault(g, 'train')
        if assign[g] == 'train':
            acc['train'] += 0
    acc['train'] = total - acc['test'] - acc['val']

    rows = []
    for sid in sorted(systems):
        g = groups[sid]
        rows.append({'system_id': sid, 'group_key': g, 'split': assign[g]})

    by_split = defaultdict(list)
    for r in rows:
        by_split[r['split']].append(r['system_id'])

    # 누수 감사: 그룹이 두 분할에 걸치는 경우가 있는지 직접 확인합니다.
    group_splits = defaultdict(set)
    for r in rows:
        group_splits[r['group_key']].add(r['split'])
    crossing = [g for g, s in group_splits.items() if len(s) > 1]

    report = {
        'seed': args.seed,
        'total_systems': total,
        'total_groups': len(members),
        'target_fractions': {'train': round(1 - args.test_frac - args.val_frac, 4),
                             'val': args.val_frac, 'test': args.test_frac},
        'actual_counts': {s: len(by_split[s]) for s in ('train', 'val', 'test')},
        'actual_fractions': {s: round(len(by_split[s]) / total, 4)
                             for s in ('train', 'val', 'test')},
        'groups_per_split': {s: len({r['group_key'] for r in rows if r['split'] == s})
                             for s in ('train', 'val', 'test')},
        'largest_group_size': max(len(v) for v in members.values()),
        'groups_crossing_splits': len(crossing),
    }
    return rows, by_split, report


POSE_FIELDS = ('pose_id', 'system_id', 'group_key', 'split', 'model', 'seed', 'sample',
               'cif_path', 'summary_path', 'sc_rmsd', 'near_native')

AMBIGUITY_FIELDS = ('system_id', 'model', 'seed', 'sample', 'split',
                    'sc_rmsd_primary', 'sc_rmsd_other', 'abs_diff',
                    'near_native_primary', 'near_native_other', 'label_flips')


def cross_check_labels(label_df, other_csv, split_of):
    """두 번째 라벨 CSV 와 sc_rmsd 를 대조해 모호한 pose 를 찾습니다.

    같은 복합체라도 대칭 사슬이 여러 벌이면 리간드를 어느 벌에 대응시키느냐에 따라
    RMSD 가 크게 달라집니다. 두 평가 CSV 가 그 대응을 다르게 풀면 같은 pose 에 다른
    sc_rmsd 가 붙습니다. 어느 쪽이 옳은지는 여기서 판정하지 않고, **어긋나는 pose 와
    시스템을 목록으로 남깁니다.** Step 4 에서 그 시스템을 뺀 수치를 같이 보고해
    결론이 거기에 흔들리는지 확인하기 위한 재료입니다.
    """
    import numpy as np
    import pandas as pd

    other = pd.read_csv(other_csv, low_memory=False)
    colmap = resolve_columns(other.columns)
    missing = [k for k in ('system_id', 'model', 'seed', 'sample', 'sc_rmsd')
               if colmap.get(k) is None]
    if missing:
        return [], {'available': False, 'other_csv': str(other_csv),
                    'reason': f'대조 CSV 에 필요한 열이 없습니다: {missing}'}

    keep = {colmap[k]: k for k in ('system_id', 'model', 'seed', 'sample', 'sc_rmsd')}
    other = other[list(keep)].rename(columns=keep)
    other['system_id'] = other['system_id'].astype(str)
    other['model'] = other['model'].astype(str)
    for key in ('seed', 'sample'):
        other[key] = pd.to_numeric(other[key], errors='coerce')
    other['sc_rmsd'] = pd.to_numeric(other['sc_rmsd'], errors='coerce')
    other = other.dropna(subset=['seed', 'sample'])
    other['seed'] = other['seed'].astype(int)
    other['sample'] = other['sample'].astype(int)

    keys = ['system_id', 'model', 'seed', 'sample']
    primary = label_df.dropna(subset=['seed', 'sample']).copy()
    primary['seed'] = primary['seed'].astype(int)
    primary['sample'] = primary['sample'].astype(int)
    merged = primary[keys + ['sc_rmsd']].merge(
        other, on=keys, how='outer', suffixes=('_primary', '_other'), indicator=True)

    only_primary = int((merged['_merge'] == 'left_only').sum())
    only_other = int((merged['_merge'] == 'right_only').sum())
    both = merged[merged['_merge'] == 'both'].copy()
    both['abs_diff'] = (both['sc_rmsd_primary'] - both['sc_rmsd_other']).abs()
    changed = both[both['abs_diff'] > 1e-6].copy()

    nn_p = changed['sc_rmsd_primary'] < NEAR_NATIVE_THRESHOLD
    nn_o = changed['sc_rmsd_other'] < NEAR_NATIVE_THRESHOLD
    changed['near_native_primary'] = nn_p.astype(int)
    changed['near_native_other'] = nn_o.astype(int)
    changed['label_flips'] = (nn_p != nn_o).astype(int)
    changed['split'] = changed['system_id'].map(split_of)
    changed['abs_diff'] = changed['abs_diff'].round(4)
    changed = changed.sort_values('abs_diff', ascending=False)

    rows = changed[list(AMBIGUITY_FIELDS)].to_dict('records')
    flip = changed[changed['label_flips'] == 1]
    per_split = {}
    for name in ('train', 'val', 'test'):
        part = changed[changed['split'] == name]
        per_split[name] = {
            'poses': int(len(part)), 'systems': int(part['system_id'].nunique()),
            'label_flips': int(part['label_flips'].sum())}
    summary = {
        'available': True,
        'other_csv': str(other_csv),
        'rows_only_in_primary': only_primary,
        'rows_only_in_other': only_other,
        'rows_compared': int(len(both)),
        'rows_differing': int(len(changed)),
        'systems_affected': int(changed['system_id'].nunique()),
        'label_flips': int(changed['label_flips'].sum()),
        'flips_primary_near_other_fail': int((nn_p & ~nn_o).sum()),
        'flips_primary_fail_other_near': int((~nn_p & nn_o).sum()),
        'other_smaller': int((changed['sc_rmsd_other'] < changed['sc_rmsd_primary']).sum()),
        'primary_smaller': int((changed['sc_rmsd_primary'] < changed['sc_rmsd_other']).sum()),
        'max_abs_diff': float(changed['abs_diff'].max()) if len(changed) else 0.0,
        'per_split': per_split,
        'note': '어느 쪽이 옳은지 판정하지 않았습니다. 대칭 사슬이 여러 벌인 복합체에서 '
                '리간드-사슬 대응을 다르게 풀면 생기는 차이로 보입니다. 방향이 한쪽으로 '
                '쏠리지 않으면(두 수가 비슷하면) 한쪽이 다른 쪽을 교정한 것이 아닙니다.',
    }
    return rows, summary


def build_pose_table(label_df, split_of, groups, layouts):
    """pose 단위 마스터 테이블을 만듭니다 — 타겟 ID · 포즈 경로 · sc_rmsd 라벨.

    Step 2 가 이 표만 읽고 바로 전처리에 들어갈 수 있도록, 포즈마다 .cif 와
    summary.json 의 전체 경로를 적어 둡니다. 경로는 시스템별 규칙(resolve_layouts)으로
    조립한 값이며, 파일이 실제로 있는지는 path_audit.csv 가 따로 확인합니다.
    """
    import numpy as np
    import pandas as pd

    df = label_df.copy()
    for key in ('model', 'seed', 'sample'):
        if key not in df.columns:
            raise ValueError(f'라벨 CSV 에 {key} 열이 없어 pose 테이블을 만들 수 없습니다.')
    df = df.dropna(subset=['seed', 'sample'])
    df['seed'] = df['seed'].astype(int)
    df['sample'] = df['sample'].astype(int)
    # EXPECTED 조합(4모델 x seed 1~5 x sample 0~4)만 남깁니다.
    df = df[df['model'].isin(MODELS)
            & df['seed'].between(min(SEEDS), max(SEEDS))
            & df['sample'].between(min(SAMPLES), max(SAMPLES))]

    df['split'] = df['system_id'].map(split_of)
    df = df[df['split'].notna()]
    df['group_key'] = df['system_id'].map(groups)
    seed_s, sample_s = df['seed'].astype(str), df['sample'].astype(str)
    df['pose_id'] = df['system_id'] + '|' + df['model'] + '|' + seed_s + '|' + sample_s

    if layouts:
        base = df['system_id'].map(lambda s: layouts.get(s, {}).get('complex_dir', ''))
        prefix = df['system_id'].map(lambda s: layouts.get(s, {}).get('prefix', ''))
        cif_name = df['system_id'].map(lambda s: layouts.get(s, {}).get('cif_name', ''))
        mid = np.where(prefix.to_numpy() == '', '', prefix + '/')
        tail = mid + df['model'] + '/seed_' + seed_s + '/sample_' + sample_s + '/'
        pose_dir = np.where(base.to_numpy() == '', '', base + '/' + tail)
        df['cif_path'] = np.where(cif_name.to_numpy() == '', '', pose_dir + cif_name)
        df['summary_path'] = np.where(pose_dir == '', '', pose_dir + SUMMARY_NAME)
    else:
        df['cif_path'] = ''
        df['summary_path'] = ''

    df['near_native'] = np.where(df['sc_rmsd'].isna(), '',
                                 (df['sc_rmsd'] < NEAR_NATIVE_THRESHOLD).astype(int).astype(str))
    df = df[list(POSE_FIELDS)].sort_values(['system_id', 'model', 'seed', 'sample'])
    return df


def split_label_stats(rows, system_rows):
    """분할별 pose·near-native 통계를 냅니다(분할이 한쪽으로 치우치지 않았는지 확인)."""
    stat_map = {r['system_id']: r for r in system_rows}
    out = {}
    for split in ('train', 'val', 'test'):
        sids = [r['system_id'] for r in rows if r['split'] == split]
        poses = sum(stat_map[s]['n_poses'] for s in sids if s in stat_map)
        labeled = sum(stat_map[s]['n_labeled'] for s in sids if s in stat_map)
        near = sum(stat_map[s]['n_near_native'] for s in sids if s in stat_map)
        has_near = sum(1 for s in sids if s in stat_map and stat_map[s]['n_near_native'] > 0)
        has_label = sum(1 for s in sids if s in stat_map and stat_map[s]['n_labeled'] > 0)
        out[split] = {
            'systems': len(sids), 'poses': poses, 'labeled_poses': labeled,
            'near_native_poses': near,
            'near_native_rate': round(near / labeled, 4) if labeled else None,
            'systems_with_near_native': has_near,
            'systems_with_any_label': has_label,
            'systems_fully_unlabeled': len(sids) - has_label,
            # 분모가 둘입니다. 뒤엣것이 실제로 평가 가능한 모집단입니다.
            'oracle_top1_all_systems': round(has_near / len(sids), 4) if sids else None,
            'oracle_top1_labeled_systems': round(has_near / has_label, 4) if has_label else None,
        }
    return out


# ────────────────────────────────────────────────────────────────────────────
# 9. 메인
# ────────────────────────────────────────────────────────────────────────────

def run(args):
    started = time.perf_counter()
    work_dir, created = setup_workspace(args.work_dir, DATA_DIR_CANDIDATES + (
        [args.data_dir] if args.data_dir else []))
    print('=' * 78, flush=True)
    print('STEP 1 — 디렉터리 세팅 · 데이터 점검 · 분할 고정', flush=True)
    print('=' * 78, flush=True)
    print(f'WORK_DIR        : {work_dir}', flush=True)
    print(f'새로 만든 폴더  : {", ".join(created) if created else "(이미 전부 있음)"}', flush=True)

    # (1) 입력 경로 해석 ------------------------------------------------------
    resolved = resolve_inputs(args)
    data_dir, label_csv, meta_csv = (resolved['data_dir'], resolved['label_csv'],
                                     resolved['meta_csv'])
    cross_csv = resolved['cross_check_label_csv']
    print(f'DATA_DIR        : {data_dir or "찾지 못함"}', flush=True)
    print(f'라벨 CSV        : {label_csv or "찾지 못함"}', flush=True)
    print(f'메타 CSV        : {meta_csv or "찾지 못함(클러스터 컬럼 없으면 MMseqs2 로 대체)"}',
          flush=True)
    print(f'교차 대조 CSV   : {cross_csv or "없음(선택 사항)"}', flush=True)
    if label_csv is None:
        raise FileNotFoundError(
            '라벨 CSV 를 찾지 못했습니다. --label-csv 로 직접 지정하세요. '
            f'시도한 경로: {json.dumps(resolved["label_csv_tried"], ensure_ascii=False)}')
    if data_dir is None:
        print('경고: DATA_DIR 을 찾지 못해 구조 파일 감사를 건너뜁니다.', flush=True)

    sources = [fingerprint(label_csv)]
    if meta_csv is not None:
        sources.append(fingerprint(meta_csv))

    # (2) 라벨 CSV 점검 -------------------------------------------------------
    print('-' * 78, flush=True)
    print('[1/5] 라벨 CSV 점검', flush=True)
    label_df, systems, system_rows, label_stats = inspect_labels(label_csv, args)
    print(f'  행 수           : {label_stats["rows"]:,}  (열 {label_stats["n_columns"]}개)', flush=True)
    print(f'  시스템 수       : {label_stats["n_systems"]:,}', flush=True)
    print(f'  pose 100개 완결 : {label_stats["systems_with_100_poses"]:,} '
          f'(불완전 {label_stats["systems_incomplete"]:,})', flush=True)
    print(f'  sc_rmsd 라벨    : {label_stats["sc_rmsd_labeled"]:,} '
          f'(결측 {label_stats["sc_rmsd_missing"]:,})', flush=True)
    if label_stats['sc_rmsd_median'] is not None:
        print(f'  sc_rmsd 분포    : min {label_stats["sc_rmsd_min"]:.3f} / '
              f'p25 {label_stats["sc_rmsd_p25"]:.3f} / median {label_stats["sc_rmsd_median"]:.3f} / '
              f'p75 {label_stats["sc_rmsd_p75"]:.3f} / max {label_stats["sc_rmsd_max"]:.3f}', flush=True)
    print(f'  라벨 없는 시스템: {label_stats["systems_fully_unlabeled"]:,} '
          f'(100 pose 전부 결측 — 학습·평가 불가) · '
          f'평가 가능 {label_stats["systems_with_any_label"]:,}', flush=True)
    print(f'  near-native(<2Å): pose {label_stats["near_native_pose_rate"]*100:.2f}% · '
          f'시스템 {label_stats["systems_with_any_near_native"]:,}', flush=True)
    print(f'  oracle Top-1 상한: 전체 기준 '
          f'{label_stats["oracle_top1_all_systems"]*100:.2f}% · '
          f'라벨 있는 시스템 기준 '
          f'{label_stats["oracle_top1_labeled_systems"]*100:.2f}%', flush=True)
    if label_stats['missing_standard_columns']:
        print(f'  주의: 표준 키 열 일부 없음 → {label_stats["missing_standard_columns"]}', flush=True)

    # 리간드 CCD 매핑(.smi 이름 확인용). 메타 CSV 에 있으면 가져옵니다.
    ccd_map = {}
    if meta_csv is not None:
        import pandas as pd
        meta_head = pd.read_csv(meta_csv, low_memory=False)
        if 'system_id' in meta_head.columns and 'ligand_ccd_code' in meta_head.columns:
            ccd_map = dict(zip(meta_head['system_id'].astype(str),
                               meta_head['ligand_ccd_code'].astype(str)))

    # (3) 파일 경로 매핑 감사 -------------------------------------------------
    print('-' * 78, flush=True)
    print(f'[2/5] DATA_DIR 경로 매핑 감사 (scope={args.audit_scope})', flush=True)
    audit_rows, audit_summary = run_audit(systems, data_dir, ccd_map, args)
    if audit_summary.get('skipped'):
        print(f'  건너뜀: {audit_summary["reason"]}', flush=True)
    else:
        print(f'  감사한 시스템   : {audit_summary["systems_audited"]:,} '
              f'({audit_summary["elapsed_seconds"]}초)', flush=True)
        print(f'  정상            : {audit_summary["systems_ok"]:,}', flush=True)
        print(f'  상태 분포       : {json.dumps(audit_summary["status_counts"], ensure_ascii=False)}',
              flush=True)
        if audit_summary['pose_files_checked']:
            print(f'  .cif 발견       : {audit_summary["total_cif_found"]:,} / '
                  f'{audit_summary["expected_cif"]:,}', flush=True)
            print(f'  summary.json    : {audit_summary["total_summary_found"]:,} / '
                  f'{audit_summary["expected_cif"]:,}', flush=True)
        print(f'  .smi 보유       : {audit_summary["systems_with_smi"]:,} '
              f'(CCD 이름 일치 {audit_summary["systems_with_ccd_matched_smi"]:,})', flush=True)
        print(f'  target.fasta    : {audit_summary["systems_with_fasta"]:,}', flush=True)

    # (4) 그룹 키 ------------------------------------------------------------
    print('-' * 78, flush=True)
    print('[3/5] 분할 그룹 키 결정', flush=True)
    groups, group_info = (None, {'available': False})
    if args.group_method in ('auto', 'cluster'):
        groups, group_info = groups_from_metadata(systems, meta_csv, label_df, args)
    if groups is None and args.group_method in ('auto', 'mmseqs'):
        if args.group_method == 'mmseqs':
            print('  --group-method mmseqs: MMseqs2 로 서열 클러스터링합니다.', flush=True)
        else:
            print(f'  포켓 클러스터 사용 불가 → MMseqs2 로 전환 '
                  f'({group_info.get("reason", "사유 미기록")})', flush=True)
        groups, mm_info = groups_from_mmseqs(systems, data_dir, work_dir, args)
        group_info = {'cluster_attempt': group_info, **mm_info}
    if groups is None:
        raise RuntimeError(
            '그룹 키를 만들지 못했습니다(포켓 클러스터·MMseqs2 둘 다 실패). '
            f'상세: {json.dumps(_jsonable(group_info), ensure_ascii=False)}')
    print(f'  방법            : {group_info.get("method")}', flush=True)
    print(f'  그룹 수         : {group_info.get("n_groups"):,}', flush=True)
    if group_info.get('column'):
        print(f'  컬럼            : {group_info["column"]} ← {group_info.get("source")}', flush=True)
    if group_info.get('systems_without_cluster'):
        print(f'  클러스터 결측   : {group_info["systems_without_cluster"]:,} '
              f'(각자 단독 그룹으로 처리)', flush=True)

    # (5) 분할 ---------------------------------------------------------------
    print('-' * 78, flush=True)
    print('[4/5] Train/Val/Test 분할', flush=True)
    split_rows, by_split, split_report = make_split(systems, groups, args)
    stats_by_split = split_label_stats(split_rows, system_rows)
    for name in ('train', 'val', 'test'):
        s = stats_by_split[name]
        print(f'  {name:<5} : 시스템 {s["systems"]:>5,} '
              f'({split_report["actual_fractions"][name]*100:5.2f}%) · '
              f'pose {s["poses"]:>7,} · 라벨없는시스템 {s["systems_fully_unlabeled"]:>3,} · '
              f'near-native {s["near_native_rate"]} · '
              f'oracle Top-1 {s["oracle_top1_labeled_systems"]} (라벨기준)', flush=True)
    if split_report['groups_crossing_splits']:
        print(f'  경고: 그룹이 분할을 가로지릅니다 '
              f'({split_report["groups_crossing_splits"]}개)', flush=True)
    else:
        print('  누수 감사       : 그룹 교차 0건', flush=True)

    # (6) 저장 ---------------------------------------------------------------
    out_dir = work_dir / 'out' / OUT_NAME
    written = []
    pose_counts, layout_summary = {}, {'skipped': True, 'reason': '--dry-run'}
    ambiguity_rows, ambiguity_summary = [], {'available': False, 'reason': '대조 CSV 미지정'}
    if args.dry_run:
        print('-' * 78, flush=True)
        print('--dry-run: 결과 파일을 쓰지 않고 종료합니다.', flush=True)
    else:
        # pose 경로 규칙을 시스템마다 한 번씩 확인합니다(대표 pose 하나만 봅니다).
        print('-' * 78, flush=True)
        print('[5/5] pose 단위 마스터 테이블 작성', flush=True)
        layouts, layout_summary = resolve_layouts(systems, data_dir, args.audit_workers)
        if layout_summary.get('skipped'):
            print(f'  경로 생략: {layout_summary["reason"]}', flush=True)
        else:
            print(f'  경로 규칙 확인 : {layout_summary["systems"]:,} 시스템 '
                  f'({layout_summary["elapsed_seconds"]}초) '
                  f'{json.dumps(layout_summary["status_counts"], ensure_ascii=False)}', flush=True)
            print(f'  CIF 파일명     : {json.dumps(layout_summary["cif_names"], ensure_ascii=False)}',
                  flush=True)

        split_of = {r['system_id']: r['split'] for r in split_rows}
        pose_table = build_pose_table(label_df, split_of, groups, layouts)

        # 두 번째 라벨 CSV 와 교차 대조(선택). 어긋나는 pose·시스템을 목록으로 남깁니다.
        if cross_csv is not None:
            ambiguity_rows, ambiguity_summary = cross_check_labels(
                label_df, cross_csv, split_of)
            if not ambiguity_summary.get('available'):
                print(f'  교차 대조 생략 : {ambiguity_summary.get("reason")}', flush=True)
            else:
                s = ambiguity_summary
                print(f'  교차 대조      : {Path(cross_csv).name}', flush=True)
                print(f'    어긋나는 pose: {s["rows_differing"]:,} '
                      f'(시스템 {s["systems_affected"]:,}, 라벨 뒤집힘 {s["label_flips"]:,}, '
                      f'최대 차이 {s["max_abs_diff"]} A)', flush=True)
                print(f'    방향         : 대조본이 더 작음 {s["other_smaller"]:,} / '
                      f'기본이 더 작음 {s["primary_smaller"]:,} '
                      f'(비슷하면 교정이 아니라 대칭 모호성)', flush=True)
                print(f'    분할별       : '
                      f'{json.dumps(s["per_split"], ensure_ascii=False)}', flush=True)
        # train.csv / val.csv / test.csv — pose 단위 마스터 테이블.
        for name in ('train', 'val', 'test'):
            part = pose_table[pose_table['split'] == name]
            pose_counts[name] = int(len(part))
            path = _guard_write(out_dir / f'{name}.csv')
            if path.exists() and not args.overwrite:
                raise FileExistsError(f'기존 파일을 덮어쓰지 않습니다(--overwrite 로 허용): {path}')
            part.to_csv(path, index=False)
            written.append(str(path))
            print(f'  {name:<5} : {len(part):>7,} pose  ->  {path.name}', flush=True)
        written.append(str(write_csv(out_dir / 'system_split.csv', split_rows,
                                     ('system_id', 'group_key', 'split'), args.overwrite)))
        written.append(str(write_csv(out_dir / 'system_label_stats.csv', system_rows,
                                     ('system_id', 'n_poses', 'n_valid_pose_keys', 'n_labeled',
                                      'n_near_native', 'best_sc_rmsd'), args.overwrite)))
        if audit_rows:
            fields = ('system_id', 'status', 'system_dir_exists', 'has_manifest', 'has_fasta',
                      'complex_dir_source', 'complex_dir', 'ligand_ccd', 'has_smi',
                      'smi_matches_ccd', 'smi_path', 'n_cif_found', 'n_summary_found',
                      'n_pose_dirs_missing', 'missing_examples', 'error')
            written.append(str(write_csv(out_dir / 'path_audit.csv', audit_rows, fields, True)))
        # 다음 단계가 경로를 다시 추측하지 않도록 해석 결과를 고정해 둡니다.
        resolved_paths = {
            'version': VERSION,
            'work_dir': str(work_dir),
            'data_dir': str(data_dir) if data_dir else None,
            'label_csv': str(label_csv),
            'meta_csv': str(meta_csv) if meta_csv else None,
            'cross_check_label_csv': str(cross_csv) if cross_csv else None,
            'config_file': str(args.config) if args.config else None,
            'split_dir': str(out_dir),
            'split_csv': str(out_dir / 'system_split.csv'),
            'features_dir': str(work_dir / 'out' / STAGE_DIRS['02_preprocess']),
            'train_dir': str(work_dir / 'out' / STAGE_DIRS['03_train']),
            'eval_dir': str(work_dir / 'out' / STAGE_DIRS['04_eval']),
            'pose_keys': ['system_id', 'model', 'seed', 'sample'],
            'column_mapping': label_stats['column_mapping'],
            'models': list(MODELS), 'seeds': list(SEEDS), 'samples': list(SAMPLES),
            'poses_per_system': EXPECTED_PER_SYSTEM,
            'label_column': 'sc_rmsd',
            'near_native_threshold': NEAR_NATIVE_THRESHOLD,
            'structure_subdir': STRUCTURE_SUBDIR,
            'cif_names': list(CIF_NAMES),
            'summary_name': SUMMARY_NAME,
            'group_method': group_info.get('method'),
            'split_seed': args.seed,
        }
        written.append(str(write_json(out_dir / 'resolved_paths.json',
                                      _jsonable(resolved_paths))))

        # 데이터셋 요약 — 총 유효 타겟 수 · 결측치 검증 · sc_rmsd 분포.
        dataset_summary = {
            'version': VERSION,
            'label_csv': str(label_csv),
            'total_systems': label_stats['n_systems'],
            'total_poses': label_stats['rows'],
            'poses_per_system': EXPECTED_PER_SYSTEM,
            'systems_with_100_poses': label_stats['systems_with_100_poses'],
            'systems_incomplete': label_stats['systems_incomplete'],
            'duplicate_pose_rows': label_stats['duplicate_pose_rows'],
            'missing_values': {
                'sc_rmsd_labeled': label_stats['sc_rmsd_labeled'],
                'sc_rmsd_missing': label_stats['sc_rmsd_missing'],
                'sc_rmsd_missing_rate': round(
                    label_stats['sc_rmsd_missing'] / label_stats['rows'], 6)
                if label_stats['rows'] else None,
                'systems_with_any_label': label_stats['systems_with_any_label'],
                'systems_fully_unlabeled': label_stats['systems_fully_unlabeled'],
                'poses_in_fully_unlabeled_systems':
                    label_stats['systems_fully_unlabeled'] * EXPECTED_PER_SYSTEM,
                'note': 'sc_rmsd 결측은 0 으로 채우지 않고 라벨 불명으로 남겼습니다. '
                        'near_native 열도 빈 값입니다. 100 pose 전부 결측인 시스템은 '
                        '학습도 평가도 불가능하므로 unlabeled_systems.txt 에 따로 적었습니다.',
            },
            'sc_rmsd_distribution': {
                k: label_stats[f'sc_rmsd_{k}']
                for k in ('min', 'p25', 'median', 'mean', 'p75', 'p95', 'max')},
            'near_native': {
                'threshold': NEAR_NATIVE_THRESHOLD,
                'poses': label_stats['near_native_poses'],
                'pose_rate': label_stats['near_native_pose_rate'],
                'systems_with_any': label_stats['systems_with_any_near_native'],
                'systems_without_any': label_stats['systems_with_no_near_native'],
                'oracle_top1_all_systems': label_stats['oracle_top1_all_systems'],
                'oracle_top1_labeled_systems': label_stats['oracle_top1_labeled_systems'],
                'note': 'pose_rate 는 무작위 Top-1 의 기대 성공률과 거의 같고, oracle 은 '
                        '어떤 스코어링 함수도 넘을 수 없는 상한입니다. 둘 사이가 실제로 벌 수 '
                        '있는 폭입니다. oracle 의 분모는 둘입니다 — all_systems 는 라벨 없는 '
                        '시스템을 실패로 치고, labeled_systems 는 평가 가능한 모집단만 셉니다. '
                        '보고할 때 어느 쪽인지 반드시 밝히세요.',
            },
            'split': {name: {'systems': len(by_split[name]),
                             'poses': pose_counts.get(name)}
                      for name in ('train', 'val', 'test')},
            'split_label_stats': stats_by_split,
            'pose_path_layout': layout_summary,
        }
        # 라벨이 한 포즈도 없는 시스템 목록. Step 2 가 이 시스템을 건너뛰면 그래프
        # 생성 비용을 그만큼 아낍니다(학습에도 평가에도 못 쓰는 포즈이므로).
        unlabeled = sorted(r['system_id'] for r in system_rows if r['n_labeled'] == 0)
        written.append(str(write_text(out_dir / 'unlabeled_systems.txt',
                                      ('\n'.join(unlabeled) + '\n') if unlabeled else '', True)))
        if ambiguity_rows:
            written.append(str(write_csv(out_dir / 'label_ambiguity.csv',
                                         ambiguity_rows, AMBIGUITY_FIELDS, True)))
            amb_systems = sorted({r['system_id'] for r in ambiguity_rows})
            written.append(str(write_text(out_dir / 'label_ambiguous_systems.txt',
                                          '\n'.join(amb_systems) + '\n', True)))
        dataset_summary['label_cross_check'] = ambiguity_summary
        written.append(str(write_json(out_dir / 'dataset_summary.json',
                                      _jsonable(dataset_summary))))

    # (7) 리포트 -------------------------------------------------------------
    changed = []
    for item in sources:
        try:
            info = Path(item['path']).stat()
            if (info.st_size, info.st_mtime_ns) != (item['size_bytes'], item['mtime_ns']):
                changed.append(item['path'])
        except OSError:
            changed.append(item['path'])

    ok = (split_report['groups_crossing_splits'] == 0 and not changed and
          label_stats['n_systems'] > 0)
    report = {
        'version': VERSION,
        'status': 'OK' if ok else 'CHECK_REQUIRED',
        'run_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.executable,
        'platform': platform.platform(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'work_dir': str(work_dir),
        'created_subdirs': created,
        'resolved_inputs': {
            'data_dir': str(data_dir) if data_dir else None,
            'label_csv': str(label_csv),
            'meta_csv': str(meta_csv) if meta_csv else None,
            'data_dir_tried': resolved['data_dir_tried'],
            'label_csv_tried': resolved['label_csv_tried'],
            'meta_csv_tried': resolved['meta_csv_tried'],
            'cross_check_label_csv': str(cross_csv) if cross_csv else None,
            'cross_check_label_csv_tried': resolved['cross_check_label_csv_tried'],
        },
        'label_cross_check': ambiguity_summary,
        'sources': sources,
        'changed_sources': changed,
        'label_inspection': label_stats,
        'path_audit': audit_summary,
        'group_key': group_info,
        'split': split_report,
        'split_label_stats': stats_by_split,
        'files_written': written,
        'pose_table': {'rows_per_split': pose_counts, 'layout': layout_summary},
        'dry_run': args.dry_run,
        'read_only_policy': {
            'data_dir_write_attempts': 0,
            'note': 'DATA_DIR 은 열기만 했습니다. 모든 쓰기는 _guard_write() 로 WORK_DIR 안으로 제한됩니다.',
        },
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'limitations': [
            '파일 존재·크기만 확인했고 .cif 내용의 정상성은 Step 2 에서 파싱하며 봅니다.',
            'sc_rmsd 결측 pose 는 0 으로 채우지 않고 라벨 불명으로 남겼습니다.',
            '--audit-scope sample 이면 전수 감사가 아니므로 전체 완결성은 라벨 CSV 기준 숫자입니다.',
        ],
    }
    if not args.dry_run:
        write_json(out_dir / 'step1_report.json', _jsonable(report))
        write_json(out_dir / 'RUN_COMPLETE.json', _jsonable({
            'status': report['status'], 'train': len(by_split['train']),
            'val': len(by_split['val']), 'test': len(by_split['test']),
            'groups_crossing_splits': split_report['groups_crossing_splits'],
        }))

    print('=' * 78, flush=True)
    print(f'STATUS: {report["status"]}  ({report["elapsed_seconds"]}초)', flush=True)
    if not args.dry_run:
        print(f'분할 파일: {out_dir}/train.csv · val.csv · test.csv  (pose 단위)', flush=True)
        print(f'요약     : {out_dir}/dataset_summary.json', flush=True)
        print(f'리포트   : {out_dir}/step1_report.json', flush=True)
        print(f'경로 고정: {out_dir}/resolved_paths.json  ← Step 2 가 이 파일을 읽습니다',
              flush=True)
    print('=' * 78, flush=True)
    return 0 if ok else 2


# 설정 파일의 split 섹션에서 받아올 값들. (인자 이름, 설정 키, 내장 기본값)
CONFIG_BACKED = (
    ('group_method', 'group_method', 'auto'),
    ('audit_scope', 'audit_scope', 'sample'),
    ('audit_sample', 'audit_sample', 200),
    ('audit_workers', 'audit_workers', 16),
    ('test_frac', 'test_frac', 0.10),
    ('val_frac', 'val_frac', 0.10),
    ('min_seq_id', 'min_seq_id', 0.30),
    ('coverage', 'coverage', 0.80),
    ('seed', 'seed', 20261120),
)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 아래 값들의 기본값은 일부러 None 입니다. 그래야 "CLI 로 준 값"과 "안 준 값"을
    # 구분해서 설정 파일을 끼워 넣을 수 있습니다. 실제 기본값은 CONFIG_BACKED 에 있습니다.
    parser.add_argument('--config', type=Path, default=None,
                        help='설정 파일(.yaml/.json). 생략하면 <work-dir>/configs/default_config.yaml')
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR,
                        help='작업 루트(쓰기 허용 경로). 기본: %(default)s')
    parser.add_argument('--data-dir', type=Path, default=None,
                        help='원시 데이터 루트(Read-Only). 생략하면 설정·후보를 탐색합니다.')
    parser.add_argument('--label-csv', type=Path, default=None,
                        help='sc_rmsd 라벨 CSV. 생략하면 설정·후보를 탐색합니다.')
    parser.add_argument('--meta-csv', type=Path, default=None,
                        help='시스템 메타데이터 CSV(포켓 클러스터 컬럼). 생략하면 설정·후보를 탐색합니다.')
    parser.add_argument('--cross-check-label-csv', type=Path, default=None,
                        help='두 번째 라벨 CSV. 주면 sc_rmsd 를 대조해 label_ambiguity.csv 를 남깁니다.')
    parser.add_argument('--group-method', choices=('auto', 'cluster', 'mmseqs'), default=None,
                        help='분할 그룹 키. auto=포켓 클러스터 우선, 실패 시 MMseqs2 (기본: auto)')
    parser.add_argument('--audit-scope', choices=('none', 'light', 'sample', 'full'), default=None,
                        help='파일 감사 범위. light=pose 파일 생략, sample=표본, full=전수 (기본: sample)')
    parser.add_argument('--audit-sample', type=int, default=None,
                        help='sample 범위에서 감사할 시스템 수 (기본: 200)')
    parser.add_argument('--audit-workers', type=int, default=None,
                        help='감사·MMseqs2 병렬 워커 수 (기본: 16)')
    parser.add_argument('--test-frac', type=float, default=None, help='기본: 0.10')
    parser.add_argument('--val-frac', type=float, default=None, help='기본: 0.10')
    parser.add_argument('--min-seq-id', type=float, default=None,
                        help='MMseqs2 서열 동일성 기준 (기본: 0.30)')
    parser.add_argument('--coverage', type=float, default=None,
                        help='MMseqs2 커버리지 기준 (기본: 0.80)')
    parser.add_argument('--mmseqs-bin', default=None)
    parser.add_argument('--seed', type=int, default=None,
                        help='분할 난수 시드. 바꾸면 분할이 달라집니다. (기본: 20261120)')
    parser.add_argument('--overwrite', action='store_true',
                        help='out/prepare_splits/ 의 기존 결과를 덮어씁니다(기본은 거부).')
    parser.add_argument('--dry-run', action='store_true',
                        help='점검만 하고 결과 파일을 쓰지 않습니다.')
    args = parser.parse_args()

    # 설정 파일을 읽습니다. --config 를 명시했는데 없으면 조용히 넘어가지 않고 멈춥니다.
    config_path = args.config
    if config_path is None:
        default_path = Path(args.work_dir) / 'configs' / 'default_config.yaml'
        config_path = default_path if default_path.is_file() else None
    elif not Path(config_path).is_file():
        parser.error(f'설정 파일이 없습니다: {config_path}')
    args.config = config_path
    try:
        args.config_values = load_config(config_path) if config_path else {}
    except Exception as exc:
        parser.error(f'설정 파일을 읽지 못했습니다 ({config_path}): {type(exc).__name__}: {exc}')

    # CLI > 설정 파일 > 내장 기본값.
    for attr, key, fallback in CONFIG_BACKED:
        if getattr(args, attr) is None:
            setattr(args, attr, config_get(args.config_values, 'split', key, default=fallback))
    if args.mmseqs_bin is None:
        args.mmseqs_bin = config_get(args.config_values, 'paths', 'mmseqs_bin',
                                     default=MMSEQS_BIN)
    if args.group_method not in ('auto', 'cluster', 'mmseqs'):
        parser.error(f'설정의 split.group_method 값이 잘못됐습니다: {args.group_method!r}')
    if args.audit_scope not in ('none', 'light', 'sample', 'full'):
        parser.error(f'설정의 split.audit_scope 값이 잘못됐습니다: {args.audit_scope!r}')

    if not (0 < args.test_frac < 1) or not (0 < args.val_frac < 1):
        parser.error('--test-frac 과 --val-frac 은 0~1 사이여야 합니다.')
    if args.test_frac + args.val_frac >= 1:
        parser.error('--test-frac + --val-frac 이 1 이상입니다.')
    if args.audit_workers < 1:
        parser.error('--audit-workers 는 1 이상이어야 합니다.')
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
