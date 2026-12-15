#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""산출물 폴더에 README.md 를 만드는 도구.

[프로젝트 규칙] `out/<script_name>/` 폴더는 그 폴더만 열어봐도 파일 하나하나가 무엇이고,
어떤 열·키를 담고 있고, 다음 단계가 어떻게 쓰는지 알 수 있어야 합니다. 이 도구가 그
README.md 를 만듭니다.

**이 도구는 산출물을 만든 스크립트와 분리되어 있습니다.** 파이프라인 스크립트는 자기
일만 하고, 이 도구가 나중에 그 폴더를 *읽어서* 문서를 씁니다. 그래서

  - 파이프라인 스크립트가 README 코드로 지저분해지지 않습니다.
  - 설명 문구만 고칠 때 46만 포즈를 다시 돌리지 않아도 됩니다.
  - 이미 만들어 둔 과거 산출물 폴더에도 나중에 붙일 수 있습니다.

숫자는 **그 폴더의 리포트 JSON에서 읽습니다.** 손으로 적지 않으므로 데이터가 바뀌면
다시 돌리기만 하면 됩니다.

실행:
    python make_run_readme.py --out-dir <WORK_DIR>/out/prepare_splits
    python make_run_readme.py --stage prepare_splits          # work-dir 기본값 사용
    python make_run_readme.py --stage prepare_splits --print  # 저장하지 않고 미리보기

새 단계를 추가하려면 아래 STAGES 에 명세 함수를 하나 더 쓰면 됩니다.
"""
import sys

sys.dont_write_bytecode = True

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

import argparse
import importlib.util
import json
import os
from pathlib import Path

VERSION = 'make_run_readme_1.0.0'
DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))
EXPECTED_PER_SYSTEM = 100


# ────────────────────────────────────────────────────────────────────────────
# 공용 유틸
# ────────────────────────────────────────────────────────────────────────────

def load_src_module(name):
    """WORK_DIR/src/<name>.py 를 위로 올라가며 찾아 불러옵니다."""
    found = next((d / 'src' / f'{name}.py' for d in Path(__file__).resolve().parents
                  if (d / 'src' / f'{name}.py').is_file()), None)
    if found is None:
        raise RuntimeError(
            f'src/{name}.py 를 찾지 못했습니다. WORK_DIR 에 src/ 가 반영됐는지 확인하세요.')
    spec = importlib.util.spec_from_file_location(f'gnn_src_{name}', found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_writer(work_dir):
    """WORK_DIR 안에만 쓰도록 막는 저장 함수를 만듭니다."""
    root = Path(os.path.abspath(work_dir))

    def writer(path, text, overwrite=True):
        target = Path(os.path.abspath(path))
        try:
            target.relative_to(root)
        except ValueError:
            raise RuntimeError(f'WORK_DIR 밖으로 쓰려고 했습니다(거부): {target}') from None
        if target.exists() and not overwrite:
            raise FileExistsError(f'기존 파일을 덮어쓰지 않습니다: {target}')
        target.write_text(text, encoding='utf-8')
        return target

    return writer


def read_json(path, default=None):
    """JSON 을 읽되 없으면 default 를 돌려줍니다."""
    path = Path(path)
    if not path.is_file():
        return {} if default is None else default
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except ValueError:
        return {} if default is None else default


def count_lines(path, minus_header=False):
    """줄 수를 셉니다. 없으면 None."""
    path = Path(path)
    if not path.is_file():
        return None
    n = 0
    with path.open('rb') as handle:
        for _ in handle:
            n += 1
    return max(0, n - 1) if minus_header else n


def pct(value):
    """0~1 비율을 퍼센트 문자열로."""
    return '' if value is None else f'{value * 100:.2f}%'


# ────────────────────────────────────────────────────────────────────────────
# 단계 1 — prepare_splits
# ────────────────────────────────────────────────────────────────────────────

def spec_prepare_splits(out_dir):
    """out/prepare_splits/ 의 README 재료를 그 폴더의 리포트에서 읽어 만듭니다."""
    summary = read_json(out_dir / 'dataset_summary.json')
    report = read_json(out_dir / 'step1_report.json')
    if not summary and not report:
        raise FileNotFoundError(
            f'{out_dir} 에 dataset_summary.json 도 step1_report.json 도 없습니다. '
            'prepare_splits.py 를 먼저 돌리세요.')

    missing = summary.get('missing_values', {})
    near = summary.get('near_native', {})
    split = summary.get('split', {})
    per_split = summary.get('split_label_stats', {})
    cross = summary.get('label_cross_check', {})
    audit = summary.get('pose_path_layout', {})
    inputs = report.get('resolved_inputs', {})
    group = report.get('group_key', {})
    split_report = report.get('split', {})
    path_audit = report.get('path_audit', {})

    n_unlabeled = missing.get('systems_fully_unlabeled')
    n_ambiguous = count_lines(out_dir / 'label_ambiguous_systems.txt')

    pose_cols = [
        ('pose_id', '`system_id|model|seed|sample`. 포즈를 가리키는 고유 키. Step 2 의 캐시 키로 그대로 쓰세요.'),
        ('system_id', '타겟(시스템) 폴더 이름. DATA_DIR 아래 폴더 이름과 같습니다.'),
        ('group_key', '분할 그룹 키(`cluster::<포켓 클러스터>`). **분할에만 씁니다 — 모델 입력에 넣지 마세요.**'),
        ('split', '`train` / `val` / `test`. 파일 안에서는 전부 같은 값입니다.'),
        ('model', '생성 모델. `af3` · `bt2` · `of3` · `pt2`'),
        ('seed', '1~5'),
        ('sample', '0~4'),
        ('cif_path', '예측 구조 파일의 절대 경로. **읽기 전용**입니다.'),
        ('summary_path', '같은 포즈의 `summary.json` 절대 경로. 신뢰도 피처가 여기서 나옵니다.'),
        ('sc_rmsd', 'GT 대비 대칭 보정 RMSD. **지도 신호 전용.** 빈 칸이면 라벨 불명(0 으로 채우지 마세요).'),
        ('near_native', '`sc_rmsd < 2.0` 이면 1, 아니면 0. `sc_rmsd` 가 비었으면 빈 칸.'),
    ]
    gt_caution = ('`sc_rmsd` 와 `near_native` 는 GT 에서 나온 값입니다. 손실 함수와 평가에만 '
                  '쓰고 모델 입력 텐서에는 절대 넣지 마세요. 배포 시점에는 존재하지 않는 값입니다.')

    files = []
    for name in ('train', 'val', 'test'):
        s = per_split.get(name, {})
        info = split.get(name, {})
        poses = info.get('poses')
        files.append({
            'name': f'{name}.csv', 'kind': 'csv',
            'rows': poses if poses is not None else count_lines(out_dir / f'{name}.csv', True),
            'role': f'{name} 세트의 **pose 단위 마스터 테이블**. '
                    f'시스템 {s.get("systems", 0):,}개'
                    f'(라벨 없는 {s.get("systems_fully_unlabeled", 0):,}개 포함, '
                    f'실제 평가 가능 {s.get("systems_with_any_label", 0):,}개), '
                    f'포즈 {poses or 0:,}개.',
            'columns': pose_cols,
            'next_step': 'Step 2(`extract_features.py`)가 이 파일만 읽고 전처리에 들어갑니다. '
                         '`cif_path` 로 구조를, `summary_path` 로 신뢰도를 읽고, '
                         '`pose_id` 를 캐시 키로 씁니다.',
            'caution': gt_caution})

    files += [
        {'name': 'dataset_summary.json', 'kind': 'json',
         'role': '데이터셋 전체 요약. 총 타겟 수, 결측 검증, `sc_rmsd` 분포, 분할별 통계.',
         'keys': [
             ('total_systems / total_poses',
              f'{summary.get("total_systems", 0):,} 시스템 / {summary.get("total_poses", 0):,} 포즈'),
             ('missing_values', '`sc_rmsd` 결측 수와, 100 포즈 전부 결측인 시스템 수'),
             ('sc_rmsd_distribution', 'min·p25·median·mean·p75·p95·max'),
             ('near_native', '임계값 2.0 기준 포즈 비율과 oracle 상한. **분모가 둘입니다** — '
                             '`oracle_top1_all_systems`(전체 기준)와 '
                             '`oracle_top1_labeled_systems`(라벨 있는 시스템 기준)'),
             ('split / split_label_stats', '분할별 시스템·포즈 수와 near-native 비율'),
             ('pose_path_layout', '시스템별 포즈 경로 규칙 탐지 결과'),
             ('label_cross_check', '두 번째 라벨 CSV 와의 대조 요약'),
         ],
         'next_step': 'Step 4 의 기준선·상한을 여기 값으로 잡습니다. 보고할 때 oracle 의 분모를 반드시 밝히세요.',
         'caution': '같은 분자라도 분모에 따라 oracle 이 '
                    f'{pct(near.get("oracle_top1_all_systems"))} 와 '
                    f'{pct(near.get("oracle_top1_labeled_systems"))} 로 갈립니다. '
                    '섞어 쓰면 성능을 부풀린 것처럼 보입니다.'},
        {'name': 'system_split.csv', 'kind': 'csv',
         'rows': count_lines(out_dir / 'system_split.csv', True),
         'role': '시스템 단위 분할표. 어느 시스템이 어느 세트인지.',
         'columns': [('system_id', '타겟 폴더 이름'),
                     ('group_key', '포켓 클러스터 기반 그룹 키'),
                     ('split', '`train` / `val` / `test`')],
         'next_step': '시스템 단위로 묶어 볼 때 씁니다. 포즈 단위 작업은 train/val/test.csv 를 쓰세요.'},
        {'name': 'system_label_stats.csv', 'kind': 'csv',
         'rows': count_lines(out_dir / 'system_label_stats.csv', True),
         'role': '시스템별 라벨 통계. 난이도를 보거나 시스템을 걸러낼 때 씁니다.',
         'columns': [('system_id', '타겟 폴더 이름'),
                     ('n_poses', 'CSV 행 수(정상이면 100)'),
                     ('n_valid_pose_keys', '유효한 (model, seed, sample) 조합 수'),
                     ('n_labeled', '`sc_rmsd` 가 있는 포즈 수. **0 이면 못 쓰는 시스템**'),
                     ('n_near_native', '`sc_rmsd < 2.0` 인 포즈 수'),
                     ('best_sc_rmsd', '그 시스템에서 가장 좋은 포즈의 `sc_rmsd`')],
         'next_step': 'Step 4 에서 난이도별로 쪼개 볼 때 씁니다.'},
        {'name': 'unlabeled_systems.txt', 'kind': 'txt',
         'rows': count_lines(out_dir / 'unlabeled_systems.txt'),
         'role': f'100 포즈 전부 `sc_rmsd` 가 없는 시스템 {n_unlabeled or 0:,}개. '
                 f'학습도 평가도 불가능합니다.',
         'next_step': 'Step 2 가 이 목록을 읽어 건너뜁니다'
                      f'(`preprocess.skip_unlabeled_systems`). 포즈 '
                      f'{(n_unlabeled or 0) * EXPECTED_PER_SYSTEM:,}개 분량의 전처리를 아낍니다.',
         'caution': '이 시스템들을 빼고 다시 분할하지 마세요. 분할은 라벨을 보기 전에 '
                    '정해야 합니다. 분할은 그대로 두고 학습·평가에서만 제외합니다.'},
        {'name': 'label_ambiguity.csv', 'kind': 'csv',
         'rows': cross.get('rows_differing'),
         'role': '두 라벨 CSV 가 `sc_rmsd` 에서 어긋나는 포즈. '
                 + (f'{cross.get("rows_differing", 0):,}행, '
                    f'시스템 {cross.get("systems_affected", 0):,}개, '
                    f'라벨이 뒤집히는 행 {cross.get("label_flips", 0):,}개, '
                    f'최대 차이 {cross.get("max_abs_diff", 0)} Å.'
                    if cross.get('available') else '(대조 CSV 미지정 시 생성되지 않습니다.)'),
         'columns': [('system_id, model, seed, sample', '포즈 식별자'),
                     ('split', '그 시스템이 속한 세트'),
                     ('sc_rmsd_primary', '기본 라벨 CSV 의 값'),
                     ('sc_rmsd_other', '대조 CSV 의 값'),
                     ('abs_diff', '두 값의 차이'),
                     ('near_native_primary / near_native_other', '각각의 2.0Å 판정'),
                     ('label_flips', '두 판정이 다르면 1')],
         'next_step': 'Step 4 에서 이 시스템들을 뺀 수치도 함께 보고해, 결론이 여기에 흔들리는지 확인합니다.',
         'caution': '어느 쪽이 옳은지 판정하지 않았습니다. 대칭 사슬이 여러 벌인 복합체에서 '
                    '리간드-사슬 대응을 다르게 푼 결과로 보입니다 — 방향이 한쪽으로 쏠리지 '
                    f'않습니다(대조본 작음 {cross.get("other_smaller", 0):,} / '
                    f'기본 작음 {cross.get("primary_smaller", 0):,}).'},
        {'name': 'label_ambiguous_systems.txt', 'kind': 'txt', 'rows': n_ambiguous,
         'role': f'위 표에 걸린 시스템 {n_ambiguous or 0:,}개의 ID 목록.',
         'next_step': 'Step 4 의 민감도 점검에서 이 목록을 빼고 다시 집계합니다.'},
        {'name': 'path_audit.csv', 'kind': 'csv',
         'rows': count_lines(out_dir / 'path_audit.csv', True),
         'role': '시스템별 파일 존재 감사. `.cif` · `summary.json` · `ligands/*.smi` · '
                 '`target.fasta` 가 실제로 있는지 확인한 결과'
                 + (f' (범위: {path_audit.get("scope")}, '
                    f'감사한 시스템 {path_audit.get("systems_audited", 0):,}개).'
                    if not path_audit.get('skipped') else ' (이번 실행에서는 건너뜀).'),
         'columns': [('system_id', '타겟 폴더 이름'),
                     ('status', '`ok` / `incomplete_poses` / `missing_summary` / '
                                '`system_dir_missing` / `complex_dir_missing`'),
                     ('complex_dir / complex_dir_source',
                      '복합체 폴더 경로와, manifest 로 찾았는지 폴더 탐색으로 찾았는지'),
                     ('ligand_ccd / has_smi / smi_matches_ccd', '리간드 CCD 코드와 `.smi` 매칭 여부'),
                     ('n_cif_found / n_summary_found',
                      '찾은 `.cif` 와 `summary.json` 개수(정상이면 각 100)'),
                     ('n_pose_dirs_missing / missing_examples', '없는 포즈 폴더 수와 예시')],
         'next_step': 'Step 2 에서 파일을 못 읽는 포즈가 나오면 여기부터 봅니다.',
         'caution': '파일의 존재와 크기만 봤습니다. `.cif` 내용이 정상인지는 Step 2 가 파싱하며 확인합니다.'},
        {'name': 'resolved_paths.json', 'kind': 'json',
         'role': '다음 단계가 경로를 다시 추측하지 않도록 고정해 둔 설정.',
         'keys': [('data_dir / label_csv / meta_csv', '이번 실행이 실제로 고른 입력 경로'),
                  ('split_dir / split_csv', '분할 산출물 위치'),
                  ('features_dir / train_dir / eval_dir', 'Step 2·3·4 의 산출물 폴더'),
                  ('pose_keys / models / seeds / samples', '포즈 식별자 규칙'),
                  ('label_column / near_native_threshold', '`sc_rmsd`, 2.0'),
                  ('structure_subdir / cif_names / summary_name', '포즈 경로 조립 규칙'),
                  ('group_method / split_seed', '분할 방식과 시드')],
         'next_step': '**Step 2 가 이 파일을 읽습니다.** 다만 `label_csv` 는 열 필요가 없습니다 — '
                      '라벨은 이미 train/val/test.csv 에 들어 있습니다.',
         'caution': '라벨 CSV 를 Step 2 에서 직접 열지 마세요. 그 파일의 열이 피처로 새어 들어갈 길을 '
                    '아예 막아두는 편이 안전합니다.'},
        {'name': 'step1_report.json', 'kind': 'json',
         'role': '이번 실행의 전체 기록. 경로 해석 시도, 라벨 분포, 감사, 분할, 누수 점검, 쓴 파일 목록.',
         'keys': [('status', '`OK` 또는 `CHECK_REQUIRED`'),
                  ('resolved_inputs', '어떤 후보 경로를 시도했고 무엇을 골랐는지'),
                  ('label_inspection', '라벨 CSV 점검 결과 전부'),
                  ('path_audit / group_key / split', '감사·그룹 키·분할 요약'),
                  ('label_cross_check', '두 라벨 CSV 대조 요약'),
                  ('script_sha256 / sources / changed_sources', '재현을 위한 지문')],
         'next_step': '결과가 이상할 때 가장 먼저 여는 파일입니다.'},
        {'name': 'RUN_COMPLETE.json', 'kind': 'json',
         'role': '실행이 끝까지 갔는지 알려주는 짧은 표식.',
         'keys': [('status', '`OK` / `CHECK_REQUIRED`'),
                  ('train / val / test', '분할별 시스템 수'),
                  ('groups_crossing_splits', '그룹이 분할을 가로지른 수. **0 이어야 정상**')],
         'next_step': '다음 단계를 돌리기 전에 이 파일이 있는지, `status` 가 `OK` 인지 확인하세요.'},
    ]
    files = [f for f in files if (out_dir / f['name']).exists()]

    intro = [
        '이 폴더는 Step 1(데이터 점검 및 누수 없는 분할)의 산출물입니다.',
        '',
        f'- 입력 라벨 CSV: `{inputs.get("label_csv")}`',
        f'- 교차 대조 CSV: `{inputs.get("cross_check_label_csv") or "없음"}`',
        f'- 원시 데이터(Read-Only): `{inputs.get("data_dir")}`',
        f'- 분할 그룹 키: {group.get("method")} '
        f'(그룹 {group.get("n_groups", 0):,}개, 시드 {split_report.get("seed")})',
        '',
        '**분할은 라벨을 보기 전에 정했습니다.** 같은 포켓 클러스터가 두 세트에 걸치지 '
        '않으므로, val/test 에는 학습 때 본 적 없는 포켓만 들어갑니다.',
    ]
    stats = [
        ('총 시스템', summary.get('total_systems')),
        ('총 포즈', summary.get('total_poses')),
        ('라벨 있는 포즈', missing.get('sc_rmsd_labeled')),
        ('라벨 없는 시스템', n_unlabeled),
        ('평가 가능 시스템', missing.get('systems_with_any_label')),
        ('train / val / test (시스템)',
         ' / '.join(str(split.get(n, {}).get('systems', '')) for n in ('train', 'val', 'test'))),
        ('train / val / test (포즈)',
         ' / '.join(str(split.get(n, {}).get('poses', '')) for n in ('train', 'val', 'test'))),
        ('무작위 Top-1 기대치 (라벨 있는 포즈 기준)', pct(near.get('pose_rate'))),
        ('oracle Top-1 상한 (전체 시스템 기준)', pct(near.get('oracle_top1_all_systems'))),
        ('oracle Top-1 상한 (라벨 있는 시스템 기준)', pct(near.get('oracle_top1_labeled_systems'))),
        ('포즈 경로 규칙 탐지', json.dumps(audit.get('status_counts', {}), ensure_ascii=False)),
        ('그룹이 분할을 가로지른 수', split_report.get('groups_crossing_splits')),
    ]
    notes = [
        '`sc_rmsd` 와 `near_native` 는 GT 에서 나온 값입니다. 손실 함수와 평가에만 쓰고 '
        '모델 입력에는 넣지 마세요. 배포 시점(블라인드 타겟)에는 존재하지 않습니다.',
        '`group_key` 도 모델 입력에 넣지 마세요. 포켓 클러스터 ID 라서 넣으면 '
        '"같은 클러스터면 같은 답"을 외웁니다.',
        '`sc_rmsd` 결측은 0 으로 채우지 않았습니다. 빈 칸은 "라벨 불명"이지 "RMSD 0"이 아닙니다.',
        'oracle Top-1 을 인용할 때는 분모를 밝히세요. 전체 시스템 기준과 '
        '라벨 있는 시스템 기준이 10%p 넘게 차이 납니다.',
        '이 폴더는 `prepare_splits.py` 가 다시 돌면 덮어써집니다(`--overwrite`). '
        '이 README 도 `make_run_readme.py` 를 다시 돌려 갱신하세요.',
    ]
    return {'script': 'prepare_splits.py',
            'produced_by': report.get('version'),
            'title': f'out/{out_dir.name}/ — `prepare_splits.py` 산출물',
            'intro': intro, 'stats': stats, 'notes': notes, 'files': files}


# ────────────────────────────────────────────────────────────────────────────
# 단계 2 — extract_features
# ────────────────────────────────────────────────────────────────────────────

def spec_extract_features(out_dir):
    """out/extract_features/ 의 README 재료를 그 폴더의 리포트에서 읽어 만듭니다."""
    report = read_json(out_dir / 'extract_report.json')
    spec = read_json(out_dir / 'graph_spec.json')
    if not report and not spec:
        raise FileNotFoundError(
            f'{out_dir} 에 extract_report.json 이 없습니다. extract_features.py 를 먼저 돌리세요.')

    columns = spec.get('global_feature_columns', [])
    cache_name = Path(report.get('cache_path', 'graphs.lmdb')).name
    files = [
        {'name': cache_name, 'kind': spec.get('cache_format', 'blobpack'),
         'rows': report.get('cache_total_records') or report.get('graphs_written'),
         'role': f'포즈별 3D 포켓 그래프 캐시. 키는 `pose_id`, 값은 '
                 f'`{spec.get("cache_codec", "zlib+pickle")}` 로 직렬화한 레코드입니다. '
                 f'**모든 GNN 모델이 공통으로 읽습니다.**',
         'keys': [('x', f'노드 피처 [N, {spec.get("num_node_features")}] float16. '
                        f'원소·방향족성·수소결합 주개/받개·혼성·잔기·pLDDT'),
                  ('pos', '노드 좌표 [N, 3] float32'),
                  ('is_ligand', '리간드 원자면 True [N]. 앞쪽이 리간드, 뒤가 포켓입니다.'),
                  ('n_ligand', '리간드 원자 수'),
                  ('global', f'global feature [{len(columns)}] float32. 결측은 NaN'),
                  ('global_names', 'global feature 열 이름(순서가 곧 의미)'),
                  ('sc_rmsd', '**라벨.** 손실 함수와 평가 전용. 결측은 NaN'),
                  ('ligand_status', '`template` / `template_multi` / `element_only`')],
         'next_step': 'Step 3(`train_gnn.py`)의 `src/dataset.py` 가 `pose_id` 로 읽습니다. '
                      '**엣지는 저장돼 있지 않습니다** — 좌표에서 '
                      '`inter_edge_cutoff`·`intra_edge_cutoff` 로 그때 만듭니다.',
         'caution': '`sc_rmsd` 를 모델 입력 텐서에 넣지 마세요. 배포 시점에는 없는 값입니다.'},
        {'name': 'graphs_index.pkl', 'kind': 'pickle',
         'rows': report.get('cache_total_records'),
         'role': 'blobpack 캐시의 인덱스. `pose_id -> (offset, length)` 사전입니다.',
         'next_step': '`src/pose_cache.CacheReader` 가 이것을 읽고 `graphs.bin` 을 seek 합니다. '
                      '둘은 한 쌍이라 따로 옮기면 안 됩니다.',
         'caution': '이 파일이 없으면 `graphs.bin` 만으로는 읽을 수 없습니다.'},
        {'name': 'feature_scaler.pkl', 'kind': 'pickle',
         'role': 'global feature 정규화 파라미터(mean/std).',
         'keys': [('columns', '열 이름'), ('mean / std', '열별 평균과 표준편차'),
                  ('count', '열별 표본 수'),
                  ('fitted_on', "`train` — train 포즈만으로 적합했습니다")],
         'next_step': 'Step 3·4 가 그대로 불러 씁니다. 다시 적합하지 마세요.',
         'caution': 'val/test 통계로 다시 적합하면 누수입니다. 이 파일을 그대로 쓰세요.'},
        {'name': 'graph_spec.json', 'kind': 'json',
         'role': '그래프 구조의 계약. 노드 피처 이름과 순서, 포켓 반경, 직렬화 방식.',
         'keys': [('node_feature_names', f'{spec.get("num_node_features")}개 열 이름(순서가 곧 의미)'),
                  ('pocket_cutoff', f'{spec.get("pocket_cutoff")} Å'),
                  ('edges_stored', 'false — 엣지는 학습 때 만듭니다'),
                  ('global_feature_columns / global_feature_source',
                   '가져온 열과 그 출처 parquet'),
                  ('cache_format / cache_codec', '캐시 형식과 직렬화 방식')],
         'next_step': '`src/dataset.py` 가 이 파일을 읽어 피처 차원을 정합니다. '
                      '노드 피처 순서를 바꾸면 캐시를 다시 만들어야 합니다.'},
        {'name': 'pose_status.csv', 'kind': 'csv',
         'rows': report.get('poses_expected'),
         'role': '포즈별 처리 결과. 실패한 포즈와 사유가 여기 남습니다.',
         'columns': [('pose_id / system_id / model / seed / sample / split', '포즈 식별자'),
                     ('status', '`ok` / `ok_no_template` / `graph_error` / `worker_error`'),
                     ('n_nodes / n_ligand_atoms / n_pocket_atoms', '그래프 크기'),
                     ('n_ligand_residues', '리간드 잔기 수(여러 벌이면 2 이상)'),
                     ('ligand_status', '템플릿 매칭 결과'),
                     ('mean_plddt', '리간드 원자 pLDDT 평균'),
                     ('error', '실패 사유')],
         'next_step': '학습에서 포즈가 모자라면 여기서 사유를 봅니다.',
         'caution': '`ok_no_template` 은 그래프는 만들었지만 **원자 순서를 템플릿에 맞추지 '
                    '못한** 포즈입니다. 화학 성질이 거친 추정값입니다.'},
        {'name': 'done_systems.txt', 'kind': 'txt',
         'rows': report.get('systems_processed'),
         'role': '처리가 끝난 시스템 목록.',
         'next_step': '`--resume` 이 이 파일을 읽어 중단 지점부터 이어서 돌립니다.'},
        {'name': 'extract_report.json', 'kind': 'json',
         'role': '이번 실행의 전체 기록.',
         'keys': [('status', '`OK` 또는 `CHECK_REQUIRED`'),
                  ('status_counts / ligand_template_status', '포즈 상태 분포'),
                  ('global_features', '가져온 열, 출처, join 성공·실패 수'),
                  ('node_counts', '노드 수의 최소·평균·p95·최대'),
                  ('script_sha256', '재현을 위한 지문')],
         'next_step': '결과가 이상할 때 가장 먼저 여는 파일입니다.'},
        {'name': 'RUN_COMPLETE.json', 'kind': 'json',
         'role': '실행이 끝까지 갔는지 알려주는 짧은 표식.',
         'keys': [('status', '`OK` / `CHECK_REQUIRED`'),
                  ('graphs_written / systems_processed', '만든 그래프와 시스템 수')],
         'next_step': 'Step 3 을 돌리기 전에 `status` 가 `OK` 인지 확인하세요.'},
    ]
    files = [f for f in files if (out_dir / f['name']).exists()]

    gf = report.get('global_features', {})
    nodes = report.get('node_counts', {})
    intro = [
        '이 폴더는 Step 2(3D 포켓 그래프 추출)의 산출물입니다. '
        '**모든 GNN 실험이 이 캐시를 공유합니다 — 한 번만 만듭니다.**',
        '',
        f'- 원시 데이터(Read-Only): `{report.get("data_dir")}`',
        f'- global feature 출처: `{gf.get("source")}`',
        f'- 포켓 반경: {spec.get("pocket_cutoff")} Å · 노드 피처 {spec.get("num_node_features")}개',
        '',
        '**consensus 와 confidence 는 여기서 계산하지 않았습니다.** 기존 `XGBoost_based` 의 '
        '41번(consensus)·08번(learned) 결과를 포즈 키로 join 해서 가져왔습니다. 같은 '
        'global feature 를 써야 기존 XGBoost 결과와 수치를 나란히 놓을 수 있습니다.',
    ]
    stats = [
        ('처리한 시스템', report.get('systems_processed')),
        ('이번 실행에서 만든 그래프', report.get('graphs_written')),
        ('캐시 전체 레코드', report.get('cache_total_records')),
        ('상태 분포', json.dumps(report.get('status_counts', {}), ensure_ascii=False)),
        ('리간드 템플릿 매칭', json.dumps(report.get('ligand_template_status', {}),
                                  ensure_ascii=False)),
        ('리간드 잔기 판정 규칙', json.dumps(report.get('ligand_rule_counts', {}),
                                    ensure_ascii=False)),
        ('global feature 열', len(columns)),
        ('global join 성공 / 결측', f'{gf.get("joined", 0):,} / {gf.get("missing", 0):,}'),
        ('노드 수 (평균 / p95 / 최대)',
         f'{nodes.get("mean") and round(nodes["mean"], 1)} / '
         f'{nodes.get("p95") and round(nodes["p95"], 1)} / {nodes.get("max")}'),
        ('걸린 시간(초)', report.get('elapsed_seconds')),
    ]
    notes = [
        '**엣지는 저장돼 있지 않습니다.** 좌표만 캐시하고 학습 때 반경 그래프로 만듭니다. '
        '그래야 엣지 기준을 바꿀 때 46만 포즈를 다시 돌리지 않아도 되고 캐시도 5배 작습니다.',
        '`sc_rmsd` 는 레코드에 들어 있지만 **라벨**입니다. 모델 입력에 넣지 마세요.',
        'global feature 는 이름을 적은 열만 가져옵니다. 출처 parquet 에는 GT 유래 열도 '
        '함께 있으니 통째로 읽지 마세요.',
        '정규화 파라미터는 train 포즈만으로 적합했습니다. 다시 적합하지 말고 '
        '`feature_scaler.pkl` 을 그대로 쓰세요.',
    ]
    return {'script': 'extract_features.py',
            'produced_by': report.get('version'),
            'title': f'out/{out_dir.name}/ — `extract_features.py` 산출물',
            'intro': intro, 'stats': stats, 'notes': notes, 'files': files}




# ────────────────────────────────────────────────────────────────────────────
# 단계 3 — train_gnn (실험별 하위 폴더)
# ────────────────────────────────────────────────────────────────────────────

def spec_train_gnn(out_dir):
    """out/train_gnn/<exp_name>/ 의 README 재료.

    이 단계는 실험 이름별로 폴더가 갈립니다. out/train_gnn/ 을 받으면 그 아래 실험
    폴더들을 훑어 한 장으로 정리하고, 실험 폴더를 직접 받으면 그 실험만 적습니다.
    """
    experiments = []
    if (out_dir / 'train_report.json').is_file():
        experiments = [out_dir]
    else:
        experiments = sorted(d for d in out_dir.iterdir()
                             if d.is_dir() and (d / 'train_report.json').is_file())
    if not experiments:
        raise FileNotFoundError(
            f'{out_dir} 에 train_report.json 이 없습니다. train_gnn.py 를 먼저 돌리세요.')

    reports = {d.name: read_json(d / 'train_report.json') for d in experiments}
    single = len(experiments) == 1 and (out_dir / 'train_report.json').is_file()
    base = out_dir if single else experiments[0]
    first = reports[base.name]

    files = [
        {'name': 'best_model.pt', 'kind': 'pickle',
         'role': f'검증 Top-1 성공률이 가장 높았던 시점의 가중치. '
                 f'**평가에는 이 파일을 씁니다.**',
         'keys': [('model', 'state_dict'),
                  ('epoch / monitor / value', '언제, 무슨 지표로, 얼마였는지'),
                  ('model_config', '그 실험의 model 섹션 사본'),
                  ('node_dim / edge_dim / global_dim', '모델을 다시 만들 때 필요한 입력 차원'),
                  ('graph_config', '엣지를 만들 때 쓴 cutoff 와 RBF 설정')],
         'next_step': 'Step 4(`evaluate_ranking.py`)가 이 파일을 읽어 test 를 다시 매깁니다.',
         'caution': '`graph_config` 가 학습 때와 달라지면 점수가 달라집니다. 평가 때 이 '
                    '파일에 적힌 값을 그대로 쓰세요.'},
        {'name': 'last_model.pt', 'kind': 'pickle',
         'role': '마지막 epoch 의 가중치. 학습을 이어서 하거나 과적합 정도를 볼 때 씁니다.',
         'next_step': '보통은 쓰지 않습니다. 평가는 `best_model.pt` 입니다.'},
        {'name': 'training_history.csv', 'kind': 'csv',
         'rows': first.get('epochs_run'),
         'role': 'epoch 별 손실과 검증 지표. 학습 곡선이 여기 있습니다.',
         'columns': [('epoch / lr / seconds', '진행 상황'),
                     ('train_loss', '총 손실 = ranking + reg_loss_weight x regression'),
                     ('train_loss_ranking', 'Dynamic Margin Ranking 항'),
                     ('train_loss_regression', 'Gaussian Decay Regression 항'),
                     ('val_top1_success_2 / _1', '검증 Top-1 성공률 (2.0Å / 1.0Å)'),
                     ('val_top3_success_2 / val_top5_success_2', 'Top-3 · Top-5'),
                     ('val_oracle_2', '**상한** — near-native 를 가진 타겟 비율'),
                     ('val_top1_mean_rmsd', '1등으로 고른 포즈의 평균 sc_rmsd'),
                     ('val_spearman', '점수와 sc_rmsd 의 순위 상관(부호를 뒤집어 클수록 좋음)'),
                     ('is_best', '이 epoch 에 best_model.pt 가 갱신됐으면 1')],
         'next_step': '학습 곡선을 그리거나 과적합 시점을 찾을 때 씁니다.',
         'caution': '`val_top1_success_2` 를 **`val_oracle_2` 와 함께** 보세요. 상한이 '
                    '0.89 인데 0.75 를 얻었다면 "89점 만점에 75점"이지 "100점 만점에 75점"이 '
                    '아닙니다.'},
        {'name': 'config_used.yaml', 'kind': 'txt',
         'role': '그 실험에 실제로 쓰인 설정 사본(상속을 전부 풀어낸 뒤의 값).',
         'next_step': '나중에 결과를 재현하거나 실험끼리 설정을 비교할 때 씁니다.',
         'caution': '원본 `configs/<실험>.yaml` 은 `extends` 로 상속만 적혀 있습니다. '
                    '실제로 적용된 값은 이 사본에 있습니다.'},
        {'name': 'train_report.json', 'kind': 'json',
         'role': '이번 학습의 전체 기록.',
         'keys': [('status / best_epoch / best_value', '결과 요약'),
                  ('model', '구조와 파라미터 수'),
                  ('data', '학습·검증 타겟과 포즈 수'),
                  ('batching', '타겟 x 포즈 x 누적 구성'),
                  ('best_metrics', 'best epoch 의 검증 지표 전부'),
                  ('gt_used_as_input', 'false — sc_rmsd 는 손실과 지표에만 쓰였습니다'),
                  ('script_sha256', '재현을 위한 지문')],
         'next_step': '결과가 이상할 때 가장 먼저 여는 파일입니다.'},
        {'name': 'RUN_COMPLETE.json', 'kind': 'json',
         'role': '학습이 끝까지 갔는지 알려주는 짧은 표식.',
         'next_step': 'Step 4 를 돌리기 전에 `status` 가 `OK` 인지 확인하세요.'},
    ]
    files = [f for f in files if (base / f['name']).exists()]

    model_info = first.get('model', {})
    data_info = first.get('data', {})
    batching = first.get('batching', {})
    intro = [
        '이 폴더는 Step 3(모델 학습)의 산출물입니다.',
        '',
        f'- 실험: `{first.get("exp_name")}` · 설정 `{first.get("config_file")}`',
        f'- 모델: `{model_info.get("model_type")}` · 파라미터 '
        f'{model_info.get("parameters", 0):,} · global 가지 '
        f'{"사용" if model_info.get("global_dim") and model_cfg_uses_global(first) else "미사용"}',
        f'- 데이터: 학습 타겟 {data_info.get("train_systems", 0):,} / '
        f'검증 타겟 {data_info.get("val_systems", 0):,}',
        f'- 배치: 타겟 {batching.get("targets_per_batch")} x 포즈 '
        f'{batching.get("poses_per_target")} x 누적 {batching.get("grad_accum_steps")}',
        '',
        '**검증 지표는 Top-1 성공률입니다**(손실이 아닙니다). 손실이 줄어도 1등을 못 고르면 '
        '쓸모가 없고, 실제 평가가 1등의 품질로 이뤄지기 때문입니다.',
    ]
    if not single:
        intro += ['', '이 폴더 아래 실험별 하위 폴더가 있습니다: '
                  + ', '.join(f'`{d.name}`' for d in experiments)]

    stats = []
    for name, rep in reports.items():
        best = rep.get('best_metrics', {})
        stats.append((f'[{name}] best epoch', rep.get('best_epoch')))
        stats.append((f'[{name}] val Top-1 (2.0Å)', best.get('val_top1_success_2')))
        stats.append((f'[{name}] val 상한(oracle)', best.get('val_oracle_2')))
        stats.append((f'[{name}] val Top-1 평균 rmsd', best.get('val_top1_mean_rmsd')))
        stats.append((f'[{name}] val Spearman', best.get('val_spearman')))
        stats.append((f'[{name}] 학습 시간(초)', rep.get('elapsed_seconds')))

    notes = [
        'Top-1 성공률은 **상한(oracle)과 함께** 읽으세요. 상한은 near-native 포즈를 가진 '
        '타겟의 비율이고, 어떤 스코어링 함수도 그 위로 못 갑니다.',
        '무작위로 찍었을 때의 기대 성공률도 함께 보세요 — 이 데이터는 포즈의 약 2/3 가 '
        '이미 2Å 안이라 무작위도 꽤 맞힙니다. 중요한 것은 **무작위 대비 이득**입니다.',
        '`sc_rmsd` 는 손실과 지표에만 쓰였습니다. 모델 입력에는 들어가지 않았습니다 — '
        '배포 시점(블라인드 타겟)에는 존재하지 않는 값입니다.',
        '실험끼리 비교할 때는 `config_used.yaml` 로 **model 섹션 외에 다른 것이 같은지** '
        '확인하세요. 다르면 성능 차이를 모델 탓으로 돌릴 수 없습니다.',
    ]
    title = ('out/train_gnn/{}/ — `train_gnn.py` 산출물'.format(first.get('exp_name'))
             if single else 'out/train_gnn/ — `train_gnn.py` 산출물 (실험별)')
    return {'script': 'train_gnn.py', 'produced_by': first.get('version'),
            'title': title, 'intro': intro, 'stats': stats, 'notes': notes, 'files': files}


def model_cfg_uses_global(report):
    """리포트의 model 섹션에서 global 가지 사용 여부를 읽습니다."""
    return bool((report.get('model') or {}).get('use_global_features', True))


# 새 단계를 추가하면 여기에 명세 함수를 등록합니다. 등록까지가 그 단계의 완성입니다.


# ────────────────────────────────────────────────────────────────────────────
# 단계 4 — evaluate_ranking
# ────────────────────────────────────────────────────────────────────────────

def spec_evaluate_ranking(out_dir):
    """out/evaluate_ranking/ 의 README 재료."""
    report = read_json(out_dir / 'eval_report.json')
    if not report:
        raise FileNotFoundError(
            f'{out_dir} 에 eval_report.json 이 없습니다. evaluate_ranking.py 를 먼저 돌리세요.')

    models = [k for k, v in (report.get('scorers') or {}).items()
              if v.get('kind') == 'model']
    baselines = [k for k, v in (report.get('scorers') or {}).items()
                 if v.get('kind') == 'baseline']
    ensembles = [k for k, v in (report.get('scorers') or {}).items()
                 if v.get('kind') == 'ensemble']
    generators = [k for k, v in (report.get('scorers') or {}).items()
                  if v.get('kind') == 'generator']
    # 2026-11-26 부터 파일 이름에 split 이 들어갑니다. 옛 산출물은 test_ 뿐입니다.
    pred_files = sorted(p.name for prefix in ('val', 'test')
                        for p in out_dir.glob(f'{prefix}_predictions_*.csv'))

    files = [
        {'name': 'benchmark_comparison.csv', 'kind': 'csv',
         'rows': len(report.get('scorers') or {}),
         'role': '**최종 성적표.** 모든 채점자(학습 모델 + 기준선)의 지표를 한 표에.',
         'columns': [
             ('scorer / kind', '채점자 이름과 종류(model / baseline)'),
             ('gain_vs_random', '무작위 기대값 대비 Top-1 이득. **이게 주지표입니다**'),
             ('share_of_headroom', '벌 수 있는 폭(상한 − 무작위) 중 몇 %를 가져갔나'),
             ('top1_2 / top3_2 / top5_2', '2.0Å 기준 Top-k 성공률'),
             ('top1_1 / top3_1 / top5_1', '1.0Å 기준 Top-k 성공률'),
             ('oracle_2 / random_2', '상한과 무작위 기대값. **절대값은 이 둘과 함께 읽으세요**'),
             ('top1_mean_rmsd / top1_median_rmsd', '1등으로 고른 포즈의 실제 sc_rmsd'),
             ('spearman', '점수와 sc_rmsd 의 순위 상관(부호를 뒤집어 클수록 좋음)'),
             ('top1_expected_2', '**동점을 무작위로 깼을 때의 기대 Top-1.** 아래 주의 참고'),
             ('top_tie_size', '1위 동점 포즈 수의 평균. 1.0 이면 동점이 없습니다'),
             ('top1_excl_ambiguous', '라벨이 모호한 시스템을 뺀 Top-1(민감도 점검)')],
         'next_step': '논문·보고서의 비교표가 이 파일입니다.',
         'caution': 'Top-1 절대값만 보면 안 됩니다. 이 데이터는 포즈의 약 2/3 가 이미 '
                    '2Å 안이라 무작위도 꽤 맞힙니다. **`gain_vs_random` 과 '
                    '`share_of_headroom` 이 실제 성능입니다.** 그리고 `top1_success_*` '
                    '는 동점을 CSV 행 순서(= 생산기/seed/sample 순서)로 깨므로, '
                    '정수 카운트 채점자(`cons_*`)에게 "먼저 나온 생산기를 고른다"는 '
                    '숨은 사전지식을 공짜로 줍니다. 점수가 연속값인 모델은 그 덕을 '
                    '못 봅니다. **채점자끼리 비교할 때는 `top1_expected_*` 를 '
                    '보세요** — 동점을 무작위로 깼을 때의 기대값이고, 동점이 없으면 '
                    '`top1_success_*` 와 같은 값입니다.'},
        {'name': 'paired_tests.csv', 'kind': 'csv', 'rows': len(report.get('paired_tests') or []),
         'role': '시스템 단위 짝 비교. **차이가 유의한지 판정합니다.**',
         'columns': [('a / b', '비교한 두 채점자'),
                     ('n_systems', '짝지은 타겟 수'),
                     ('mean_diff', 'a − b 의 Top-1 성공률 차이'),
                     ('paired_se', '짝 차이의 표준오차'),
                     ('sigma', 'mean_diff / paired_se'),
                     ('significant_2sigma', '|sigma| >= 2 이면 True'),
                     ('wins / losses / ties', 'a 가 이긴·진·같은 타겟 수')],
         'next_step': '"A 가 B 보다 낫다"고 쓰기 전에 이 파일에서 `significant_2sigma` 를 확인하세요.',
         'caution': '짝을 지어야 "이 타겟은 원래 어렵다" 같은 공통 요인이 상쇄됩니다. '
                    'val 427 타겟에서 Top-1 의 최소 눈금은 0.23%p 이고, 같은 모델을 두 번 '
                    '돌려도 타겟 2개가 흔들립니다. **타겟 2~3개 미만의 차이는 잡음입니다.**'},
        {'name': 'eval_report.json', 'kind': 'json',
         'role': '이번 평가의 전체 기록.',
         'keys': [('split / systems / poses', '무엇을 평가했나'),
                  ('random_baseline / oracle / headroom', '기준선과 상한'),
                  ('scorers', '채점자마다 종류·체크포인트·학습 epoch'),
                  ('summaries', '채점자별 집계 지표 전부'),
                  ('summaries_excluding_ambiguous', '라벨 모호 시스템을 뺀 집계'),
                  ('paired_tests', '짝 비교 결과'),
                  ('gt_used_for_scoring', 'false — sc_rmsd 는 채점에만 썼습니다')],
         'next_step': '수치를 다시 확인하거나 재현할 때 이 파일을 봅니다.'},
        {'name': 'RUN_COMPLETE.json', 'kind': 'json',
         'role': '평가가 끝까지 갔는지 알려주는 짧은 표식.',
         'next_step': '`best` 에 가장 높은 Top-1 을 낸 채점자 이름이 들어갑니다.'},
    ]
    for name in pred_files:
        files.append(
            {'name': name, 'kind': 'csv',
             'role': f'`{name.split("_predictions_", 1)[1][:-4]}` 의 포즈별 예측. '
                     f'타겟마다 포즈 전부의 점수와 순위.',
             'columns': [('system_id / pose_id', '포즈 식별자'),
                         ('pred_score', '모델이 낸 점수(높을수록 좋다고 판단)'),
                         ('pred_rank', '타겟 안에서의 순위(1 = 1등)'),
                         ('sc_rmsd', '실제 정답. **채점용이며 모델은 보지 않았습니다**')],
             'next_step': '어떤 타겟에서 틀렸는지, 어떤 포즈를 잘못 골랐는지 들여다볼 때 씁니다.'})
    files = [f for f in files if (out_dir / f['name']).exists()]

    summaries = report.get('summaries') or {}
    tag = '2'
    best = max(summaries, key=lambda k: summaries[k].get('top1_success_2', -1)) \
        if summaries else None
    intro = [
        f'이 폴더는 Step 4(**{report.get("split")}** 셋 블라인드 재순위)의 산출물입니다.',
        '',
        f'- 평가 모집단: 타겟 {report.get("systems", 0):,} · 포즈 {report.get("poses", 0):,}',
        f'- 무작위 기대값 {report.get("random_baseline")} · 상한 {report.get("oracle")} '
        f'· 벌 수 있는 폭 {report.get("headroom")}',
        f'- 학습 모델 {len(models)}개: ' + (', '.join(f'`{m}`' for m in models) or '없음'),
        f'- 기준선 {len(baselines)}개: ' + (', '.join(f'`{b}`' for b in baselines) or '없음'),
        f'- 앙상블 {len(ensembles)}개: ' + (', '.join(f'`{e}`' for e in ensembles) or '없음')
        + ('  (학습 없이 타겟 안 순위를 평균한 채점자)' if ensembles else ''),
        f'- 생산기 기준선 {len(generators)}개: '
        + (', '.join(f'`{g}`' for g in generators) or '없음')
        + ('  (포즈를 고르지 않고 **생산기만** 고르면 얼마인가)' if generators else ''),
        '',
        '**점수를 낼 때 `sc_rmsd` 는 쓰이지 않았습니다.** 채점할 때만 썼습니다 — '
        '배포 시점(블라인드 타겟)과 같은 조건입니다.',
    ]
    stats = [('평가 split', report.get('split')),
             ('타겟 수', report.get('systems')),
             ('무작위 기대값', report.get('random_baseline')),
             ('상한(oracle)', report.get('oracle')),
             ('벌 수 있는 폭', report.get('headroom')),
             ('가장 높은 Top-1', best),
             ('라벨 모호로 제외한 시스템', report.get('ambiguous_systems_excluded')),
             ('걸린 시간(초)', report.get('elapsed_seconds'))]
    for name, summary in sorted(summaries.items(),
                                key=lambda kv: -(kv[1].get('top1_success_2') or 0)):
        gain = (summary.get('top1_success_2', 0) or 0) - (report.get('random_baseline') or 0)
        stats.append((f'[{name}] Top-1 / 이득',
                      f'{summary.get("top1_success_2"):.4f} / {gain:+.4f}'))
    notes = [
        'Top-1 절대값이 아니라 **무작위 대비 이득**을 보세요. 이 데이터는 포즈의 약 2/3 가 '
        '이미 2Å 안이라 아무거나 찍어도 꽤 맞습니다.',
        '차이를 주장하기 전에 `paired_tests.csv` 의 `significant_2sigma` 를 확인하세요. '
        '타겟 2~3개 미만의 차이는 잡음입니다.',
        '`summaries_excluding_ambiguous` 와 `top1_excl_ambiguous` 는 라벨이 모호한 시스템을 '
        '뺀 수치입니다. 본 수치와 크게 다르면 결론이 그 시스템들에 기대고 있다는 뜻입니다.',
        'test 는 모델·피처 선택에 쓰지 않습니다. 개선을 시험할 때는 `--split val` 로 '
        '돌리고, test 는 마지막에 한 번만 여세요.',
    ]
    return {'script': 'evaluate_ranking.py', 'produced_by': report.get('version'),
            'title': f'out/{out_dir.name}/ — `evaluate_ranking.py` 산출물',
            'intro': intro, 'stats': stats, 'notes': notes, 'files': files}


def spec_prepare_splits_frozen(out_dir):
    """`make_frozen_split.py` 산출물. 새로 쪼갠 것이 아니라 공용 고정 분할을
    이 계열의 형식으로 옮겨 적은 것이라, prepare_splits 와는 남기는 것이 다르다."""
    report = read_json(out_dir / 'frozen_split_report.json')
    if not report:
        raise FileNotFoundError(
            f'{out_dir} 에 frozen_split_report.json 이 없습니다. '
            'make_frozen_split.py 를 먼저 돌리세요.')
    sp = report.get('splits', {})
    intro = [
        '이 폴더는 **공용 고정 분할**(dev 3,680 / test 923)을 이 계열이 읽는 형식으로 '
        '옮겨 적은 것입니다. 새로 쪼갠 것이 아닙니다 — 기존 포즈 표의 `split` 열만 '
        '다시 매겼으므로 `out/extract_features/` 의 그래프를 그대로 씁니다.',
        '다른 계열과 test 셋을 맞추기 위한 것입니다. 자세한 경위는 '
        '`../../README.md` 의 "분할이 두 벌입니다" 절에 있습니다.',
    ]
    stats = [('val 로 뗀 폴드', f'cv_fold = {report.get("val_fold")} (dev 안에서만)')]
    for name in ('train', 'val', 'test'):
        v = sp.get(name, {})
        stats.append((f'{name} 계 / 포즈',
                      f'{v.get("systems", 0):,} / {v.get("poses", 0):,}'))
    stats.append(('클러스터 총수', report.get('clusters_total', 0)))
    stats.append(('dev·test 양쪽에 걸친 클러스터',
                  report.get('clusters_spanning_dev_test', '?')))
    notes = [
        '**왜 val 을 dev 안에서 떼나.** 조기 종료는 모델을 고르는 일입니다. test 를 '
        '보고 고르면 그 test 로 잰 성적은 더 이상 "처음 보는 것"이 아닙니다.',
        '**누수 검사.** 서열이 비슷한 표적을 묶은 클러스터가 dev 와 test 양쪽에 '
        '걸치면 `make_frozen_split.py` 가 멈춥니다. 위 수치가 0 이 아니면 쓰면 안 됩니다.',
        '원래 분할(`out/prepare_splits/`)은 건드리지 않습니다. 둘 다 남겨 둡니다.',
    ]
    files = [
        {'name': f'{n}.csv',
         'role': f'{n} 포즈 표. `prepare_splits/` 와 열이 같고 `split` 값만 다릅니다.',
         'rows': sp.get(n, {}).get('poses')}
        for n in ('train', 'val', 'test')
    ]
    files.append({'name': 'frozen_split_report.json',
                  'role': '어디서 와서 어떻게 갈랐는지와 누수 검사 결과.'})
    files.append({'name': 'label_ambiguous_systems.txt',
                  'role': '`prepare_splits/` 에서 그대로 복사. 평가가 같이 찾습니다.'})
    files = [f for f in files if (out_dir / f['name']).exists()]
    return {'script': 'make_frozen_split.py',
            'produced_by': report.get('version'),
            'title': f'out/{out_dir.name}/ — `make_frozen_split.py` 산출물',
            'intro': intro, 'stats': stats, 'notes': notes, 'files': files}


STAGES = {
    'prepare_splits': spec_prepare_splits,
    'prepare_splits_frozen': spec_prepare_splits_frozen,
    'extract_features': spec_extract_features,
    'train_gnn': spec_train_gnn,
    'evaluate_ranking': spec_evaluate_ranking,
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR,
                        help='작업 루트. 기본: %(default)s')
    parser.add_argument('--stage', choices=sorted(STAGES),
                        help='산출물 폴더 이름(= out/ 아래 폴더). --out-dir 대신 씁니다.')
    parser.add_argument('--out-dir', type=Path, default=None,
                        help='산출물 폴더를 직접 지정합니다.')
    parser.add_argument('--print', dest='preview', action='store_true',
                        help='저장하지 않고 화면에 출력만 합니다.')
    args = parser.parse_args()

    if args.out_dir is None and args.stage is None:
        parser.error('--stage 또는 --out-dir 중 하나는 있어야 합니다.')
    out_dir = Path(os.path.abspath(
        args.out_dir if args.out_dir is not None else args.work_dir / 'out' / args.stage))
    if not out_dir.is_dir():
        parser.error(f'산출물 폴더가 없습니다: {out_dir}')

    stage = args.stage or out_dir.name
    if stage not in STAGES:
        parser.error(f'명세가 없는 단계입니다: {stage} (있는 것: {", ".join(sorted(STAGES))})')

    readme = load_src_module('run_readme')
    payload = STAGES[stage](out_dir)
    text = readme.render_run_readme(**payload)

    if args.preview:
        print(text)
        return 0
    path = make_writer(args.work_dir)(out_dir / 'README.md', text, True)
    print(f'작성: {path}')
    print(f'파일 {len(payload["files"])}개 설명, {len(text.splitlines())}줄')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
