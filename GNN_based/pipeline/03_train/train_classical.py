#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""고전 채점자(선형·XGBoost)를 **GNN 분할로 다시 학습**해 같은 눈금에 올립니다.

**왜 이 스크립트가 필요한가** (2026-11-26)

    지금까지 두 프로젝트의 수치를 나란히 못 놓았습니다. 분할이 다릅니다.

        고전   2분할  dev 3,680 / test 923      평가 모수 = oracle 타겟만, 상한 1.000
        GNN    3분할  train / val 427 / test 393  평가 모수 = 전체 타겟,    상한 0.870

    둘 다 같은 포켓 군집 1,437 개를 쓰는데 **배정이 다릅니다.** 실제로 세어 보면
    GNN test 331 개 중 **259 개(78.2%)가 고전 분할의 dev** 입니다. 고전 모델을
    GNN test 에 그냥 돌리면 78% 가 학습에 쓴 타겟이라 누수입니다.

    양쪽 모두 test 인 교집합은 **72 시스템 / 39 군집** 뿐이고, 그 39 군집은 고전 dev 에
    하나도 없어 깨끗합니다. 그런데 72 개의 2σ 분해능이 ±0.0614 로, 우리가 가르려는
    차이(0.005~0.03)의 2~12 배입니다. **깨끗하지만 쓸 수 없습니다.**

    그래서 **싼 쪽을 다시 학습합니다.** 선형은 파라미터 8 개, XGBoost 는 100 트리·깊이 2
    입니다. GNN 10 종을 고전 분할로 다시 돌리면 GPU 로 수십 시간인데, 이쪽은 CPU 로
    수십 분입니다. 고전 피처 행렬은 4,603 시스템 전부를 덮으므로 GNN 의 train/val/test
    어디든 값이 있습니다.

    끝나면 처음으로 이것들이 **같은 모수·같은 지표·짝 검정**으로 비교됩니다.
        선형 2종 · XGBoost 6종 · GNN 10종 · cons_nn1_total 단독 · 생성기 · 무작위

**사전 등록 — 돌린 뒤에 바꾸지 않습니다.**

    모수      GNN 분할의 train 으로 학습, val/test 로 평가. 전체 타겟(oracle 필터 없음)
    라벨      sc_rmsd. 성공 = < 2.0Å. 보조 보고 1.0Å
    지표      기대 Top-1 (1위 동점 집합 안의 좋은 포즈 비율). 동점을 배열 순서로 깨지 않음
    판정      짝 검정 2σ. σ = 평균차 / 그 차의 표준오차
    학습기    40_learner_ladder.py 의 LEARNERS 를 **값 그대로** 복사 (아래 LEARNERS)
    집합      40·45 가 쓴 것 그대로 (아래 FEATURE_SETS). 새로 고르지 않습니다
    칸        아래 CELLS 8 개. 실행 중에 늘리지 않습니다
    시드      xgb 5 개 (40번과 같은 값). 선형은 볼록 문제라 1 개

**[GT 금지 규칙]** 피처 행렬에는 `sc_rmsd`·`qs_best`·`ligand_rmsd` 같은 정답 유래 열이
    함께 있습니다. **이름을 적은 열만** 읽고, 금지 목록에 걸리면 멈춥니다. 라벨은 분할
    CSV 의 `sc_rmsd` 에서만 옵니다.

**test 는 기본으로 열지 않습니다.** `--splits val` 이 기본이고, test 는 `--splits val,test`
    로 명시해야 열립니다. 이 칸들은 GNN test 를 한 번도 본 적이 없으므로, 여는 순간이
    이 모델들의 첫 test 입니다.

산출물: out/train_classical/<tag>/
    {val,test}_predictions_<칸>.csv   pose 단위 점수. 04_eval 의 형식과 같음
    summary.csv                       칸 × 분할 지표표
    paired_tests.csv                  칸 vs (GNN 모델·기준선) 짝 검정
    report.json                       사전 등록·쓴 열·자기 점검 결과
    RUN_COMPLETE.json                 정상 종료 표시

실행 예:
    # val 만 (기본). 먼저 이것부터
    python train_classical.py --tag val1
    # val + test
    python train_classical.py --tag full1 --splits val,test
    # 라벨 결함 타겟 제외 — GNN 쪽 331/354 모수와 맞춤
    python train_classical.py --tag clean1 --splits val,test \
           --exclude-systems ../../label_issue_systems.csv
    # 코드 경로만 확인 (시드 1개, 칸 2개)
    python train_classical.py --tag smoke --quick

의존성: pandas · numpy · pyarrow · xgboost · scikit-learn (서버 vina_gpu 환경에 있음).
    torch 를 쓰지 않습니다 — 그래서 src/losses.py 를 import 하지 않고 지표를 여기서
    계산합니다. 대신 **자기 점검**으로 out/evaluate_ranking/ 의 GNN 예측 CSV 를 다시
    재서 기존 보고와 같은 값이 나오는지 확인합니다. 어긋나면 지표가 다른 것입니다.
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
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'train_classical_0.1.0'
OUT_NAME = 'train_classical'

DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))

# ── 사전 등록 상수 ─────────────────────────────────────────────────────────
PRIMARY_THRESHOLD = 2.0
THRESHOLDS = (2.0, 1.0)
TOPK = (1, 3, 5)
# 40_learner_ladder.py 의 SEEDS 와 같은 값입니다.
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)
POSE_KEYS = ('system_id', 'model', 'seed', 'sample')

# 학습용 등급. 30_graded_model.py 의 RELEVANCE_BINS 를 그대로 옮겼습니다.
# (상한 Å, 등급) 이며 그 외는 0. 2.0Å 가 성공 기준과 일치하도록 경계에 포함시켜
# 등급 3 이상이 곧 near-native 가 되게 맞춘 것입니다.
RELEVANCE_BINS = ((1.0, 4), (2.0, 3), (3.0, 2), (5.0, 1))

GNINA = ('affinity_score_only', 'cnn_score_score_only', 'cnn_affinity_score_only')
# 37_run_freeze_v2 의 feature_order.json 순서 그대로. xgboost 는 이름이 아니라
# **위치**를 보므로 순서를 바꾸면 오류 없이 틀린 점수가 나옵니다.
FROZEN7 = ('affinity_score_only', 'cnn_affinity_score_only', 'cnn_score_score_only',
           'lig_bond_len_max_A', 'ligand_sasa_complex_A2',
           'pl_min_distance_A', 'top_pocket_score')
FEATURE_SETS = {
    'B1': ('affinity_score_only',),
    'F3': GNINA,
    'F7': FROZEN7,
    'B2': ('affinity_score_only', 'cons_nn1_total'),
    'B3': ('affinity_score_only', 'cons_nn1_total', 'conf_iptm'),
}

# 단조 방향 — **외부 지식으로만** 정합니다. gnina 문서: affinity 는 낮을수록(더 음수),
# CNNscore·CNNaffinity 는 높을수록 좋습니다. 다른 열은 방향을 모르므로 자유(0).
MONO_DIRECTION = {'affinity_score_only': -1, 'cnn_score_score_only': 1,
                  'cnn_affinity_score_only': 1}

LINEAR_C = 1.0
LEARNERS = {
    # kind='none' 은 학습 없이 원시값을 줄세웁니다. 부호는 train 에서 한 번 정합니다.
    'none':           {'kind': 'none'},
    'linear':         {'kind': 'linear'},
    'xgb_small_mono': {'kind': 'xgb', 'n_estimators': 100, 'max_depth': 2,
                       'learning_rate': 0.05, 'mono': True},
    'xgb_mono':       {'kind': 'xgb', 'n_estimators': 400, 'max_depth': 6,
                       'learning_rate': 0.05, 'mono': True},
}
# 돌릴 칸. 패널 1·2 의 모든 막대를 GNN 분할에서 재현합니다.
CELLS = (
    ('B1_raw',            'B1', 'none'),
    ('F3_linear',         'F3', 'linear'),
    ('F7_linear',         'F7', 'linear'),
    ('F3_xgb_small_mono', 'F3', 'xgb_small_mono'),
    ('F7_xgb_small_mono', 'F7', 'xgb_small_mono'),
    ('F7_xgb_mono',       'F7', 'xgb_mono'),
    ('B2_xgb_small_mono', 'B2', 'xgb_small_mono'),
    ('B3_xgb_small_mono', 'B3', 'xgb_small_mono'),
)
QUICK_CELLS = ('B1_raw', 'B2_xgb_small_mono')

# [GT 금지] 피처로 절대 들어가면 안 되는 열. 부분 문자열로 검사합니다.
FORBIDDEN_SUBSTRINGS = ('sc_rmsd', 'ligand_rmsd', 'qs_best', 'qs_global',
                        'lddt', 'near_native', 'tm_score')


def _tag(threshold):
    """지표 이름에 붙는 꼬리표. src/losses.py 의 식과 같게 맞춥니다.

    **주의**: `f'{2.0:g}'` 는 `'2'` 입니다 — `'2p0'` 이 아닙니다(%g 가 뒤의 0 을 버림).
    그래서 키는 `top1_expected_2` 이고, 손으로 `2p0` 이라 적으면 조용히 KeyError 가 됩니다.
    """
    return f'{threshold:g}'.replace('.', 'p')


PRIMARY_TAG = _tag(PRIMARY_THRESHOLD)            # '2'
SECOND_TAG = _tag(min(THRESHOLDS))               # '1'
KEY_EXPECTED = f'top1_expected_{PRIMARY_TAG}'
KEY_EXPECTED_TIGHT = f'top1_expected_{SECOND_TAG}'
KEY_RANDOM = f'random_{PRIMARY_TAG}'
KEY_ORACLE = f'oracle_{PRIMARY_TAG}'


# ────────────────────────────────────────────────────────────────────────────
# 쓰기 보호 — WORK_DIR 밖으로는 한 바이트도 나가지 않습니다.
# ────────────────────────────────────────────────────────────────────────────

def guard_write(path, work_dir):
    resolved = Path(path).resolve()
    root = Path(work_dir).resolve()
    if root not in resolved.parents and resolved != root:
        raise ValueError(f'작업 폴더 밖으로 쓰려고 했습니다: {resolved}\n'
                         f'허용된 뿌리: {root}')
    return resolved


# ────────────────────────────────────────────────────────────────────────────
# 설정 (pyyaml 이 없으면 필요한 줄만 긁습니다)
# ────────────────────────────────────────────────────────────────────────────

def read_feature_matrix_path(config_path):
    """default_config.yaml 의 paths.feature_matrix_parquet 를 읽습니다."""
    text = Path(config_path).read_text(encoding='utf-8')
    try:
        import yaml
        data = yaml.safe_load(text) or {}
        value = (data.get('paths') or {}).get('feature_matrix_parquet')
        if value:
            return str(value)
    except ImportError:
        pass
    match = re.search(r'^\s*feature_matrix_parquet:\s*(\S+)\s*$', text, re.M)
    if not match:
        raise ValueError(f'{config_path} 에서 paths.feature_matrix_parquet 를 못 찾았습니다. '
                         f'--matrix 로 직접 주세요.')
    return match.group(1)


# ────────────────────────────────────────────────────────────────────────────
# 입력
# ────────────────────────────────────────────────────────────────────────────

def load_split(split_dir, name):
    """out/prepare_splits/<name>.csv — pose 단위 마스터 테이블."""
    import pandas as pd
    path = Path(split_dir) / f'{name}.csv'
    if not path.is_file():
        raise FileNotFoundError(f'분할 파일이 없습니다: {path}\n'
                                f'01_split/prepare_splits.py 를 먼저 돌리세요.')
    frame = pd.read_csv(path)
    need = set(POSE_KEYS) | {'pose_id', 'sc_rmsd'}
    missing = need - set(frame.columns)
    if missing:
        raise ValueError(f'{path} 에 열이 없습니다: {sorted(missing)}')
    frame = frame[frame['sc_rmsd'].notna()].copy()
    frame['system_id'] = frame['system_id'].astype(str)
    frame['model'] = frame['model'].astype(str)
    frame['seed'] = frame['seed'].astype(int)
    frame['sample'] = frame['sample'].astype(int)
    frame['sc_rmsd'] = frame['sc_rmsd'].astype(float)
    return frame[list(POSE_KEYS) + ['pose_id', 'sc_rmsd']]


def load_features(parquet_path, columns):
    """피처 행렬에서 **이름을 적은 열만** 읽습니다.

    02_preprocess/extract_features.py 의 load_global_features 와 같은 규율입니다.
    통째로 읽지 않는 이유: 그 parquet 에 정답 유래 열이 함께 있습니다.
    """
    import pandas as pd
    import pyarrow.parquet as pq
    bad = [c for c in columns
           if any(s in c.lower() for s in FORBIDDEN_SUBSTRINGS)]
    if bad:
        raise ValueError(f'[GT 금지] 피처로 쓸 수 없는 열입니다: {bad}')
    names = set(pq.ParquetFile(parquet_path).schema.names)
    missing = [c for c in columns if c not in names]
    if missing:
        raise ValueError(
            f'피처 행렬에 없는 열입니다: {missing}\n'
            f'  행렬: {parquet_path}\n'
            f'  44 v3 가 중복으로 제외한 열이 있을 수 있습니다'
            f'(예: ligand_sasa_complex_A2 는 ligand_buried_fraction 과 r=-0.990).\n'
            f'  --drop-missing 을 주면 그 열만 빼고 진행합니다(집합이 달라지므로 기록됩니다).')
    for key in POSE_KEYS:
        if key not in names:
            raise ValueError(f'피처 행렬에 포즈 키 열이 없습니다: {key}')
    frame = pd.read_parquet(parquet_path, columns=list(POSE_KEYS) + list(columns))
    frame['system_id'] = frame['system_id'].astype(str)
    frame['model'] = frame['model'].astype(str)
    frame['seed'] = frame['seed'].astype(int)
    frame['sample'] = frame['sample'].astype(int)
    return frame


def existing_columns(parquet_path, columns):
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(parquet_path).schema.names)
    return [c for c in columns if c in names], [c for c in columns if c not in names]


def read_exclude(path):
    """제외할 시스템 목록. 평문 목록이거나 첫 열이 system_id 인 CSV."""
    out = set()
    if not path:
        return out
    with Path(path).open(newline='', encoding='utf-8') as handle:
        sample = handle.readline()
        handle.seek(0)
        if ',' in sample:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header and header[0].strip() != 'system_id':
                if header and header[0].strip():
                    out.add(header[0].strip())
            for row in reader:
                if row and row[0].strip():
                    out.add(row[0].strip())
        else:
            for line in handle:
                line = line.strip()
                if line and not line.startswith('#'):
                    out.add(line)
    return out


# ────────────────────────────────────────────────────────────────────────────
# 지표 — src/losses.py 의 system_metrics 와 같은 정의입니다(torch 없이)
# ────────────────────────────────────────────────────────────────────────────

def system_row(scores, sc_rmsd):
    """타겟 하나의 지표. 점수가 높을수록 좋은 포즈라고 봅니다.

    기대 Top-1 = **1위 동점 집합 안에서 좋은 포즈의 비율**입니다. 동점을 배열 순서로
    깨면 "먼저 나온 프로그램"이라는 공짜 사전지식이 섞입니다(정수 카운트 기준선에서
    1위 동점이 평균 20~47개). 표본을 뽑지 않고 정확히 계산하며, 동점이 없으면 보통
    Top-1 과 같습니다.
    """
    import numpy as np
    scores = np.asarray(scores, dtype=float)
    sc_rmsd = np.asarray(sc_rmsd, dtype=float)
    out = {'n_poses': int(scores.size)}
    best = np.nanmax(scores)
    tied = scores == best
    out['top_tie_size'] = float(tied.sum())
    out['top1_rmsd'] = float(np.nanmin(sc_rmsd[tied]))
    # 동점은 안정 정렬이라 배열 순서로 깨집니다. k>=3 은 그대로 보고하고,
    # 비교·판정에는 기대 Top-1 만 씁니다.
    order = np.argsort(-scores, kind='mergesort')
    for thr in THRESHOLDS:
        tag = f'{thr:g}'.replace('.', 'p')
        good = sc_rmsd < thr
        out[f'top1_expected_{tag}'] = float(good[tied].mean())
        for k in TOPK:
            out[f'top{k}_{tag}'] = float(good[order[:k]].any())
        out[f'oracle_{tag}'] = float(good.any())
        out[f'random_{tag}'] = float(good.mean())
    if scores.size > 2 and np.unique(scores).size > 1 and np.unique(sc_rmsd).size > 1:
        out['spearman'] = -float(_spearman(scores, sc_rmsd))
    else:
        out['spearman'] = float('nan')
    return out


def _spearman(a, b):
    import numpy as np
    ra, rb = _avg_ranks(a), _avg_ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum() / denom) if denom else float('nan')


def _avg_ranks(value):
    """동점은 평균 순위를 줍니다. argsort(argsort(v)) 는 동점에 임의의 서로 다른
    순위를 줘서 정수 카운트 열을 과대평가합니다(04_eval 에서 고친 것과 같은 함정)."""
    import numpy as np
    value = np.asarray(value, dtype=float)
    order = np.argsort(value, kind='mergesort')
    ranks = np.empty(value.size, dtype=float)
    i = 0
    while i < value.size:
        j = i
        while j + 1 < value.size and value[order[j + 1]] == value[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def aggregate(rows):
    import numpy as np
    if not rows:
        return {}
    out = {'n_systems': len(rows)}
    keys = set()
    for row in rows:
        keys |= set(row.keys())
    for key in sorted(keys - {'n_poses'}):
        values = np.array([row.get(key, np.nan) for row in rows], dtype=float)
        finite = values[np.isfinite(values)]
        out[key] = float(finite.mean()) if finite.size else float('nan')
        if key == 'spearman':
            out['spearman_n'] = int(finite.size)
    out['n_poses'] = int(sum(row.get('n_poses', 0) for row in rows))
    return out


def paired(a_by_system, b_by_system):
    """짝 검정. 타겟마다 두 채점자의 차이를 내고 그 평균이 얼마나 흔들리는지 봅니다."""
    import numpy as np
    common = sorted(set(a_by_system) & set(b_by_system))
    if len(common) < 3:
        return None
    diff = np.array([a_by_system[s] - b_by_system[s] for s in common], dtype=float)
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(diff.size)) if diff.size > 1 else float('nan')
    return {'n': int(diff.size), 'mean_diff': mean, 'paired_se': se,
            'sigma': (mean / se if se else float('nan')),
            'wins': int((diff > 0).sum()), 'losses': int((diff < 0).sum()),
            'ties': int((diff == 0).sum())}


# ────────────────────────────────────────────────────────────────────────────
# 학습
# ────────────────────────────────────────────────────────────────────────────

def relevance(sc_rmsd):
    """sc_rmsd -> 학습용 등급 0~4. 느슨한 경계부터 덮어써 겹치지 않게 합니다."""
    import numpy as np
    rel = np.zeros(sc_rmsd.shape, dtype=np.int16)
    for upper, grade in sorted(RELEVANCE_BINS, key=lambda p: -p[0]):
        rel[sc_rmsd < upper] = grade
    return rel


def zscore_within(matrix, codes):
    """시스템 안에서 z-score. 분산이 0 인 열은 0 으로 둡니다.

    선형은 눈금에 민감합니다. 타겟 안에서 표준화하면 "이 타겟에서 상대적으로 큰가"가
    되어, 타겟 간 난이도 차이가 가중치에 섞이지 않습니다.
    """
    import numpy as np
    out = np.zeros_like(matrix, dtype=np.float64)
    order = np.argsort(codes, kind='mergesort')
    start = 0
    while start < order.size:
        end = start
        while end + 1 < order.size and codes[order[end + 1]] == codes[order[start]]:
            end += 1
        idx = order[start:end + 1]
        block = matrix[idx]
        mean = block.mean(axis=0)
        std = block.std(axis=0)
        usable = std > 1e-12
        z = np.zeros_like(block, dtype=np.float64)
        z[:, usable] = (block[:, usable] - mean[usable]) / std[usable]
        out[idx] = z
        start = end + 1
    return out


def pairable_mask(codes, label, keep):
    """라벨이 시스템 안에서 전부 같은 시스템은 순위 정보가 없어 학습에서 뺍니다."""
    import numpy as np
    dead = []
    for code in np.unique(codes[keep]):
        sel = keep & (codes == code)
        if np.unique(label[sel]).size < 2:
            dead.append(code)
    if not dead:
        return keep, []
    return keep & ~np.isin(codes, dead), [int(c) for c in dead]


def make_xgb(spec, feature_names, threads, seed):
    """40_learner_ladder.py 의 make_xgb 와 같은 인자입니다."""
    from xgboost import XGBRanker
    kwargs = dict(
        n_estimators=spec['n_estimators'], max_depth=spec['max_depth'],
        learning_rate=spec['learning_rate'], subsample=0.8, colsample_bytree=0.8,
        tree_method='hist', n_jobs=threads, random_state=seed,
        objective='rank:ndcg', eval_metric=f'ndcg@{max(TOPK)}',
        lambdarank_pair_method='topk',
        lambdarank_num_pair_per_sample=max(max(TOPK), 8),
        ndcg_exp_gain=False)
    if spec.get('mono'):
        kwargs['monotone_constraints'] = tuple(
            MONO_DIRECTION.get(f, 0) for f in feature_names)
    return XGBRanker(**kwargs)


def fit_score(spec, feature_names, train, evals, threads, seeds):
    """학습해서 각 평가 분할의 점수를 돌려줍니다.

    train 은 (X, sc_rmsd, codes), evals 는 {이름: (X, codes)}.
    xgb 는 시드마다 학습해 점수를 **시드 평균**으로 냅니다(40번과 같음).
    """
    import numpy as np
    X_tr, y_tr, codes_tr = train
    extra = {}

    if spec['kind'] == 'none':
        # 학습 없음 — 부호만 train 에서 정합니다. 내림차순 점수가 되도록 맞춥니다.
        column = X_tr[:, 0]
        finite = np.isfinite(column) & np.isfinite(y_tr)
        sign = 1.0
        if finite.sum() > 10:
            rho = _spearman(column[finite], y_tr[finite])
            # rho > 0 이면 "값이 클수록 rmsd 가 크다" = 나쁘다 -> 뒤집습니다.
            sign = -1.0 if rho > 0 else 1.0
        extra['direction'] = sign
        return {name: sign * X[:, 0] for name, (X, _) in evals.items()}, extra

    if spec['kind'] == 'linear':
        from sklearn.linear_model import LogisticRegression
        near = (y_tr < PRIMARY_THRESHOLD).astype(np.int8)
        keep, dead = pairable_mask(codes_tr, near, np.ones(y_tr.size, dtype=bool))
        Z = zscore_within(X_tr, codes_tr)
        model = LogisticRegression(C=LINEAR_C, max_iter=2000, solver='lbfgs')
        model.fit(Z[keep], near[keep])
        extra['coef'] = [round(float(c), 5) for c in model.coef_[0]]
        extra['intercept'] = round(float(model.intercept_[0]), 5)
        extra['dropped_systems'] = len(dead)
        extra['n_train_poses'] = int(keep.sum())
        return ({name: model.decision_function(zscore_within(X, codes))
                 for name, (X, codes) in evals.items()}, extra)

    rel = relevance(y_tr)
    keep, dead = pairable_mask(codes_tr, rel, np.ones(y_tr.size, dtype=bool))
    extra['dropped_systems'] = len(dead)
    extra['n_train_poses'] = int(keep.sum())
    # xgboost 의 qid 는 **정렬되어 있어야** 합니다.
    idx = np.argsort(codes_tr[keep], kind='mergesort')
    Xk, relk, qid = X_tr[keep][idx], rel[keep][idx], codes_tr[keep][idx]
    acc = {name: np.zeros(X.shape[0], dtype=np.float64) for name, (X, _) in evals.items()}
    importances = np.zeros(len(feature_names), dtype=np.float64)
    for seed in seeds:
        model = make_xgb(spec, feature_names, threads, seed)
        model.fit(Xk, relk, qid=qid)
        imp = getattr(model, 'feature_importances_', None)
        if imp is not None:
            importances += np.asarray(imp, dtype=np.float64)
        for name, (X, _) in evals.items():
            acc[name] += model.predict(X)
    for name in acc:
        acc[name] /= len(seeds)
    extra['importance'] = [round(float(v / len(seeds)), 5) for v in importances]
    extra['seeds'] = list(seeds)
    return acc, extra


# ────────────────────────────────────────────────────────────────────────────
# 자기 점검 — 지표가 04_eval 과 같은지 확인합니다
# ────────────────────────────────────────────────────────────────────────────

def selfcheck(eval_dir, split, exclude):
    """out/evaluate_ranking/<split>_predictions_*.csv 를 다시 재서 돌려줍니다.

    여기서 나온 값이 기존 보고(RESULTS.md · eval_report.json)와 다르면 이 스크립트의
    지표가 04_eval 과 다른 것입니다. 그때는 숫자를 비교하면 안 됩니다.
    """
    import numpy as np
    import pandas as pd
    out = {}
    pattern = f'{split}_predictions_*.csv'
    for path in sorted(Path(eval_dir).glob(pattern)):
        name = path.name[len(f'{split}_predictions_'):-len('.csv')]
        frame = pd.read_csv(path)
        if not {'system_id', 'pred_score', 'sc_rmsd'} <= set(frame.columns):
            continue
        frame = frame[frame['sc_rmsd'].notna() & frame['pred_score'].notna()]
        if exclude:
            frame = frame[~frame['system_id'].astype(str).isin(exclude)]
        rows, percase = [], {}
        for sysid, part in frame.groupby('system_id', sort=False):
            row = system_row(part['pred_score'].to_numpy(), part['sc_rmsd'].to_numpy())
            rows.append(row)
            percase[str(sysid)] = row[KEY_EXPECTED]
        if rows:
            out[name] = {'summary': aggregate(rows), 'percase': percase}
    return out


# ────────────────────────────────────────────────────────────────────────────
# 본체
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='고전 채점자(선형·XGBoost)를 GNN 분할로 재학습해 같은 눈금에 올립니다.')
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument('--config', type=Path, default=None,
                        help='기본 <work-dir>/configs/default_config.yaml')
    parser.add_argument('--matrix', default=None,
                        help='피처 행렬 parquet. 기본은 설정의 paths.feature_matrix_parquet')
    parser.add_argument('--split-dir', type=Path, default=None,
                        help='기본 <work-dir>/out/prepare_splits')
    parser.add_argument('--eval-dir', type=Path, default=None,
                        help='자기 점검용 GNN 예측 CSV 폴더. 기본 <work-dir>/out/evaluate_ranking')
    parser.add_argument('--tag', required=True, help='산출물 폴더 이름')
    parser.add_argument('--splits', default='val',
                        help="평가 분할. 'val' 기본. test 는 'val,test' 로 명시해야 열립니다")
    parser.add_argument('--cells', nargs='*', default=None, help='돌릴 칸 이름(기본 전부)')
    parser.add_argument('--exclude-systems', default=None,
                        help='제외할 시스템 목록(평문 또는 첫 열이 system_id 인 CSV)')
    parser.add_argument('--drop-missing', action='store_true',
                        help='행렬에 없는 열은 집합에서 빼고 진행(기록됩니다)')
    parser.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS', 8)))
    parser.add_argument('--quick', action='store_true', help='시드 1개·칸 2개. 코드 경로 확인용')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    import numpy as np
    import pandas as pd

    work_dir = args.work_dir.resolve()
    config = args.config or (work_dir / 'configs' / 'default_config.yaml')
    split_dir = args.split_dir or (work_dir / 'out' / 'prepare_splits')
    eval_dir = args.eval_dir or (work_dir / 'out' / 'evaluate_ranking')
    matrix = args.matrix or read_feature_matrix_path(config)
    if not Path(matrix).is_file():
        raise FileNotFoundError(f'피처 행렬이 없습니다: {matrix}')

    eval_splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    for name in eval_splits:
        if name not in ('val', 'test'):
            raise ValueError(f"--splits 는 val/test 만 받습니다: {name}")
    cell_names = args.cells or (list(QUICK_CELLS) if args.quick
                                else [c[0] for c in CELLS])
    cells = [c for c in CELLS if c[0] in set(cell_names)]
    unknown = set(cell_names) - {c[0] for c in CELLS}
    if unknown:
        raise ValueError(f'모르는 칸입니다: {sorted(unknown)}\n'
                         f'가능한 칸: {[c[0] for c in CELLS]}')
    seeds = SEEDS[:1] if args.quick else SEEDS

    out_dir = guard_write(work_dir / 'out' / OUT_NAME / args.tag, work_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f'비어 있지 않은 폴더입니다(--overwrite 로 허용, 또는 mv 로 치우세요): '
                              f'{out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'{VERSION}', flush=True)
    print(f'  작업 폴더   : {work_dir}', flush=True)
    print(f'  피처 행렬   : {matrix}', flush=True)
    print(f'  분할        : {split_dir}', flush=True)
    print(f'  평가 분할   : {eval_splits}'
          + ('   <-- test 를 엽니다' if 'test' in eval_splits else ''), flush=True)
    print(f'  칸          : {[c[0] for c in cells]}', flush=True)
    print(f'  시드        : {list(seeds)}', flush=True)
    print(f'  산출물      : {out_dir}', flush=True)
    print('', flush=True)

    exclude = read_exclude(args.exclude_systems)
    if exclude:
        print(f'제외 목록: {len(exclude)} 시스템 ({args.exclude_systems})', flush=True)

    # ── 열 모으기 ──────────────────────────────────────────────────────────
    wanted = sorted({c for _, s, _ in cells for c in FEATURE_SETS[s]})
    present, absent = existing_columns(matrix, wanted)
    dropped = []
    if absent:
        if not args.drop_missing:
            raise ValueError(
                f'피처 행렬에 없는 열입니다: {absent}\n'
                f'  44 v3 가 중복으로 제외한 열이 있을 수 있습니다.\n'
                f'  --drop-missing 을 주면 그 열만 빼고 진행합니다(집합이 달라지므로 기록됩니다).')
        dropped = absent
        print(f'** 행렬에 없어 빼는 열: {absent}  (집합이 달라집니다) **', flush=True)
    sets = {name: tuple(c for c in cols if c in set(present))
            for name, cols in FEATURE_SETS.items()}

    features = load_features(matrix, present)
    print(f'피처 행렬 적재: {len(features):,} pose × {len(present)} 열', flush=True)

    # ── 분할 적재 + 조인 ──────────────────────────────────────────────────
    frames = {}
    for name in ['train'] + eval_splits:
        part = load_split(split_dir, name)
        if exclude:
            before = part['system_id'].nunique()
            part = part[~part['system_id'].isin(exclude)]
            print(f'  {name:<5}: 제외로 시스템 {before - part["system_id"].nunique()} 개 빠짐',
                  flush=True)
        merged = part.merge(features, on=list(POSE_KEYS), how='left', indicator=True)
        matched = int((merged['_merge'] == 'both').sum())
        print(f'  {name:<5}: {len(part):>7,} pose / 시스템 {part["system_id"].nunique():>5,} '
              f'· 행렬 매칭 {matched:,} ({100.0 * matched / max(len(part), 1):.1f}%)', flush=True)
        merged = merged.drop(columns=['_merge'])
        frames[name] = merged
    print('', flush=True)

    # 시스템 -> 정수 코드
    all_systems = sorted(set().union(*[set(f['system_id']) for f in frames.values()]))
    code_of = {s: i for i, s in enumerate(all_systems)}

    # ── 자기 점검 ──────────────────────────────────────────────────────────
    checks, reference = {}, {}
    for name in eval_splits:
        got = selfcheck(eval_dir, name, exclude)       # 한 번만 읽습니다
        reference[name] = {k: v['percase'] for k, v in got.items()}
        checks[name] = {k: {'n_systems': v['summary'].get('n_systems'),
                            'top1_expected': round(
                                v['summary'].get(KEY_EXPECTED, float('nan')), 4),
                            'random': round(v['summary'].get(KEY_RANDOM, float('nan')), 4),
                            'oracle': round(v['summary'].get(KEY_ORACLE, float('nan')), 4)}
                        for k, v in got.items()}
        if got:
            print(f'자기 점검 — {eval_dir.name}/{name}_predictions_*.csv 를 이 지표로 다시 쟤:', flush=True)
            for k, v in sorted(checks[name].items(),
                               key=lambda kv: -(kv[1]['top1_expected'] or 0)):
                print(f'   {k:<22} 기대Top-1 {v["top1_expected"]:.4f}  '
                      f'(무작위 {v["random"]:.4f} · 상한 {v["oracle"]:.4f}) '
                      f'n={v["n_systems"]}', flush=True)
            print('   ^ 기존 보고(RESULTS.md)와 다르면 지표가 다른 것이니 비교하지 마세요.',
                  flush=True)
        else:
            print(f'자기 점검 건너뜀 — {eval_dir}/{name}_predictions_*.csv 가 없습니다.', flush=True)
        print('', flush=True)

    # ── 칸마다 학습 ───────────────────────────────────────────────────────
    summary_rows, paired_rows, fit_notes = [], [], {}
    percase_by_cell = {name: {} for name in eval_splits}

    for cell, set_name, learner in cells:
        cols = sets[set_name]
        if not cols:
            print(f'{cell}: 쓸 열이 없어 건너뜁니다.', flush=True)
            continue
        spec = LEARNERS[learner]
        tr = frames['train']
        X_tr = tr[list(cols)].to_numpy(dtype=np.float64)
        X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
        y_tr = tr['sc_rmsd'].to_numpy(dtype=np.float64)
        codes_tr = tr['system_id'].map(code_of).to_numpy(dtype=np.int64)

        evals = {}
        for name in eval_splits:
            ev = frames[name]
            X = np.nan_to_num(ev[list(cols)].to_numpy(dtype=np.float64),
                              nan=0.0, posinf=0.0, neginf=0.0)
            evals[name] = (X, ev['system_id'].map(code_of).to_numpy(dtype=np.int64))

        scores, extra = fit_score(spec, cols, (X_tr, y_tr, codes_tr),
                                  evals, args.threads, seeds)
        extra['features'] = list(cols)
        extra['learner'] = learner
        fit_notes[cell] = extra

        for name in eval_splits:
            ev = frames[name].copy()
            ev['pred_score'] = scores[name]
            rows, percase = [], {}
            for sysid, part in ev.groupby('system_id', sort=False):
                row = system_row(part['pred_score'].to_numpy(), part['sc_rmsd'].to_numpy())
                rows.append(row)
                percase[str(sysid)] = row[KEY_EXPECTED]
            agg = aggregate(rows)
            percase_by_cell[name][cell] = percase

            # 예측 CSV — 04_eval 과 같은 5열 형식
            ev = ev.sort_values(['system_id', 'pred_score'],
                                ascending=[True, False], kind='mergesort')
            ev['pred_rank'] = ev.groupby('system_id', sort=False).cumcount() + 1
            path = guard_write(out_dir / f'{name}_predictions_{cell}.csv', work_dir)
            ev[['system_id', 'pose_id', 'pred_score', 'pred_rank', 'sc_rmsd']].to_csv(
                path, index=False)

            rnd = agg.get(KEY_RANDOM)
            orc = agg.get(KEY_ORACLE)
            exp = agg.get(KEY_EXPECTED)
            share = (100.0 * (exp - rnd) / (orc - rnd)) if None not in (exp, rnd, orc) else None
            summary_rows.append({
                'cell': cell, 'feature_set': set_name, 'learner': learner,
                'n_features': len(cols), 'split': name,
                'n_systems': agg.get('n_systems'),
                'top1_expected': round(exp, 4) if exp is not None else None,
                'top3': round(agg.get(f'top3_{PRIMARY_TAG}', float('nan')), 4),
                'top5': round(agg.get(f'top5_{PRIMARY_TAG}', float('nan')), 4),
                'top1_expected_1A': round(agg.get(KEY_EXPECTED_TIGHT, float('nan')), 4),
                'random': round(rnd, 4) if rnd is not None else None,
                'oracle': round(orc, 4) if orc is not None else None,
                'gain_vs_random': round(exp - rnd, 4) if None not in (exp, rnd) else None,
                'headroom_share_pct': round(share, 1) if share is not None else None,
                'spearman': round(agg.get('spearman', float('nan')), 4),
                'spearman_n': agg.get('spearman_n'),
                'top_tie_size': round(agg.get('top_tie_size', float('nan')), 2),
            })
            print(f'{cell:<22} {name:<5} 기대Top-1 {exp:.4f}  '
                  f'(무작위 {rnd:.4f} · 상한 {orc:.4f} · 폭의 {share:5.1f}%)  '
                  f'rho {agg.get("spearman", float("nan")):.3f}  n={agg.get("n_systems")}',
                  flush=True)

    # ── 짝 검정 ───────────────────────────────────────────────────────────
    print('', flush=True)
    for name in eval_splits:
        pool = dict(percase_by_cell[name])
        pool.update(reference.get(name, {}))
        for cell in percase_by_cell[name]:
            for other, other_percase in sorted(pool.items()):
                if other == cell:
                    continue
                got = paired(percase_by_cell[name][cell], other_percase)
                if got is None:
                    continue
                paired_rows.append({'split': name, 'a': cell, 'b': other,
                                    'metric': KEY_EXPECTED,
                                    **{k: (round(v, 4) if isinstance(v, float) else v)
                                       for k, v in got.items()}})
        shown = [r for r in paired_rows if r['split'] == name]
        print(f'짝 검정 — {name} ({len(shown)} 쌍). |sigma| >= 2 만 표시:', flush=True)
        hits = [r for r in shown if abs(r.get('sigma') or 0) >= 2.0]
        if hits:
            for r in sorted(hits, key=lambda r: -(r['sigma'] or 0)):
                print(f'   {r["a"]:<22} vs {r["b"]:<22} {r["mean_diff"]:+.4f} '
                      f'± {r["paired_se"]:.4f}  ({r["sigma"]:+.2f} sigma)  '
                      f'승 {r["wins"]:>3} 패 {r["losses"]:>3}', flush=True)
        else:
            print('   없습니다. 전부 2sigma 안이라 구분되지 않습니다.', flush=True)
        print('', flush=True)

    # ── 기록 ──────────────────────────────────────────────────────────────
    def write_csv(path, rows):
        path = guard_write(path, work_dir)
        if not rows:
            path.write_text('', encoding='utf-8')
            return str(path)
        fields = list(rows[0].keys())
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return str(path)

    written = [write_csv(out_dir / 'summary.csv', summary_rows),
               write_csv(out_dir / 'paired_tests.csv', paired_rows)]

    report = {
        'version': VERSION,
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'preregistration': {
            'primary_threshold': PRIMARY_THRESHOLD,
            'metric': f'{KEY_EXPECTED} (1위 동점 집합 안 좋은 포즈 비율)',
            'verdict': '짝 검정 2sigma',
            'population': 'GNN 분할. 전체 타겟(oracle 필터 없음)',
            'learners_copied_from': '03_train/40_learner_ladder.py LEARNERS',
            'relevance_bins_copied_from': '03_train/_lib/30_graded_model.py RELEVANCE_BINS',
            'frozen7_order_from': 'out/models/37_run_freeze_v2/feature_order.json',
            'seeds': list(seeds),
            'cells': [list(c) for c in cells],
        },
        'inputs': {
            'feature_matrix': str(matrix),
            'split_dir': str(split_dir),
            'eval_dir': str(eval_dir),
            'eval_splits': eval_splits,
            'exclude_systems_file': args.exclude_systems,
            'excluded_count': len(exclude),
            'columns_used': present,
            'columns_dropped': dropped,
            'feature_sets_effective': {k: list(v) for k, v in sets.items()},
        },
        'selfcheck': checks,
        'fits': fit_notes,
        'outputs': written,
        'opens_test': 'test' in eval_splits,
    }
    report_path = guard_write(out_dir / 'report.json', work_dir)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding='utf-8')
    complete = guard_write(out_dir / 'RUN_COMPLETE.json', work_dir)
    complete.write_text(json.dumps(
        {'version': VERSION, 'cells': len(cells), 'splits': eval_splits,
         'finished_utc': report['finished_utc']}, ensure_ascii=False, indent=2),
        encoding='utf-8')

    print(f'기록: {out_dir}', flush=True)
    print('  summary.csv · paired_tests.csv · report.json · '
          '{val,test}_predictions_<칸>.csv', flush=True)


if __name__ == '__main__':
    main()
