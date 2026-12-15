#!/usr/bin/env python3
"""다음 사이클 3단계. "B1 과 같은 성능을 내는 가장 단순한 형태"를 dev 에서 찾습니다.

**test 를 열지 않습니다.** dev out-of-fold(18번 클러스터 폴드)로만 잽니다.

왜 이걸 하는가 (39번 결과, 2026-11-10)

    굳힌 7-feature XGBoost 가 test 에서 affinity_score_only 단독과 구분되지 않았다
    (k=1 537 vs 540, p=0.85). k=3·5 와 고운 경계에서는 단독이 오히려 앞섰다.
    나머지 6개 feature 의 기여는 0 ~ +0.01 사이이며 지금 데이터로는 못 잰다.

    그러면 질문이 바뀐다. "B1 을 이기는 학습기"는 안 나온다 — 학습기끼리 차이가
    검출 한계(dev 약 0.014) 를 넘을 리 없다. 대신 **같은 성능이면서 외우지 않는
    형태**가 있으면 그게 더 좋은 산출물이다. 현재 모델의 암기 격차는 0.15 다
    (in-sample +0.1991 vs OOF +0.0494).

    그리고 다음 단계(합의 feature 추출)에서 **어떤 학습기 위에 얹을지**를 여기서
    정한다. 외우는 학습기에 feature 를 더 주면 그것도 외운다(33번의 교훈).

사다리 — feature 집합 × 학습기 (사전 등록, 실행 후 추가·삭제 없음)

    feature 집합
      F1   affinity_score_only 하나
      F3   gnina 점수 셋 (affinity, cnn_score, cnn_affinity)
      F7   37번이 굳힌 anchor 7개
      F7C  F7 + 시스템 내 상수 feature 전부   <- "상수를 넣으면 달라지나" 직접 검증

    학습기
      linear     시스템 내 z-score -> 로지스틱 회귀(이진 2Å). 가중치 n개뿐이라 못 외운다
      xgb        37번과 같은 XGBRanker (400 트리, 깊이 6, lr 0.05)       <- 현재
      xgb_mono   xgb + 단조 제약. gnina 셋만 방향을 못 박는다(외부 지식). 나머지 자유
      xgb_small  깊이 2, 100 트리. 자유를 줄인 트리

    칸 10개
      1  F1  × xgb          단독 feature 를 학습 절차에 통과시키면 깎이나
      2  F3  × linear
      3  F3  × xgb
      4  F3  × xgb_mono
      5  F3  × xgb_small
      6  F7  × linear
      7  F7  × xgb          = 현재. 35번 dev OOF +0.0494 재현 확인
      8  F7  × xgb_mono
      9  F7  × xgb_small
     10  F7C × xgb          상수 15개의 값어치

    대조군
      B1       affinity 원시값 줄세우기 (학습 없음). 39번과 같은 방향(낮을수록 좋다)
      random   해석식 무작위

측정
    dev OOF  5폴드 × 시드 5개. 경계 2.0Å(주)·1.0Å. k=1·3·5. 규칙 A.
    in-sample  dev 전체로 학습해 dev 를 다시 예측. 암기 격차 = in-sample − OOF (k=1, 2.0Å)

판정 (사전 등록)
    동급   OOF k=1 lift(2.0Å, 시드 평균) >= B1 − 2·SE(B1)
    우세   >= B1 + 2·SE(B1)
    제안   동급인 칸 중 암기 격차 최소. 동률이면 feature 수 적은 쪽, 그다음 단순한 학습기
           (linear < xgb_small < xgb_mono < xgb)
    test 를 열지 않는다. 최종 결정은 사람이 한다.

출력: out/models/40_run_ladder[_TAG]/
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import time

# 39번을 통해 38~28번까지 불러옵니다(경계 재라벨·평가·통계 코드를 그대로 씁니다).
# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('common/paths.py 를 찾지 못했습니다. pipeline/ 안에서 실행해야 합니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)

# 공통 모듈과 src 모듈에서 바로 가져옵니다. 예전에는 앞 번호 스크립트를 통째로
# 불러 그 안을 거쳐 봤고, 그래서 28번까지 사슬이 이어졌습니다.
_evaluate = _paths.load_common('evaluate')
_io = _paths.load_common('io')
_matrix = _paths.load_src('matrix')
_rules = _paths.load_src('rules')
_train = _paths.load_src('train')
_t39_path = _paths.locate('39_baseline_contrast.py')
_tspec = importlib.util.spec_from_file_location('contrast_support', _t39_path)
contrast = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(contrast)
diagnosis = contrast.diagnosis

VERSION = 'learner_ladder_0.1.0'
# 모델을 학습·선별하는 단계의 산출물은 전부 out/models/<러너이름[_태그]>/ 아래로 모읍니다.
# (설정 하나 = 폴더 하나 규약. 예전에는 작업 종류마다 폴더가 따로였습니다 — 'ladder')
OUT_KIND = 'models'
OUT_BASE = '40_run_ladder'
KEYS = _matrix.KEYS
BASE = _matrix.BASE
DEFAULT_MATRIX = _matrix.DEFAULT_MATRIX
DEFAULT_FREEZE = diagnosis.DEFAULT_FREEZE
HEADLINE_RULE = _evaluate.HEADLINE_RULE
TOPK = (1, 3, 5)

# ── 사전 등록 상수 ─────────────────────────────────────────────────────────
PRIMARY_THRESHOLD = 2.0
THRESHOLDS = (2.0, 1.0)
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)
PRIMARY_BASELINE = 'affinity_score_only'
GNINA = ('affinity_score_only', 'cnn_score_score_only', 'cnn_affinity_score_only')
# 단조 방향 — 외부 지식으로만 정합니다. gnina 문서: affinity 는 낮을수록(더 음수),
# CNNscore·CNNaffinity 는 높을수록 좋습니다. 다른 feature 는 방향을 모르므로 자유(0).
MONO_DIRECTION = {'affinity_score_only': -1, 'cnn_score_score_only': 1,
                  'cnn_affinity_score_only': 1}
# 시스템 내 상수 판정: 시스템의 99% 이상에서 고유값이 1개면 상수로 봅니다.
CONSTANT_SHARE = 0.99
# 학습기 설정. xgb 는 37번 spec 과 같습니다.
LEARNERS = {
    'linear':    {'kind': 'linear'},
    'xgb':       {'kind': 'xgb', 'n_estimators': 400, 'max_depth': 6,
                  'learning_rate': 0.05, 'mono': False},
    'xgb_mono':  {'kind': 'xgb', 'n_estimators': 400, 'max_depth': 6,
                  'learning_rate': 0.05, 'mono': True},
    'xgb_small': {'kind': 'xgb', 'n_estimators': 100, 'max_depth': 2,
                  'learning_rate': 0.05, 'mono': False},
    # 사후 추가(2026-11-10, --post-hoc 일 때만). first 에서 small 과 mono 가 각각
    # 효과가 있어 둘을 같이 거는 칸이 빠져 있었습니다.
    'xgb_small_mono': {'kind': 'xgb', 'n_estimators': 100, 'max_depth': 2,
                       'learning_rate': 0.05, 'mono': True},
}
SIMPLICITY = {'linear': 0, 'xgb_small_mono': 1, 'xgb_small': 2, 'xgb_mono': 3, 'xgb': 4}
CELLS = (
    (1, 'F1', 'xgb'), (2, 'F3', 'linear'), (3, 'F3', 'xgb'), (4, 'F3', 'xgb_mono'),
    (5, 'F3', 'xgb_small'), (6, 'F7', 'linear'), (7, 'F7', 'xgb'),
    (8, 'F7', 'xgb_mono'), (9, 'F7', 'xgb_small'), (10, 'F7C', 'xgb'))
# ── 사후 칸. first(291896) 결과를 본 뒤 추가했으므로 사전 등록이 아닙니다. ──────
# --post-hoc 을 줄 때만 돌고, 보고서에 post_hoc=True 로 표시됩니다.
#   first 에서 본 것: small(깊이2·100트리)은 격차를 0.15->0.014 로 줄이면서 B1 을 이겼고,
#   mono 는 F3 에서 격차를 80% 줄였다. 둘을 같이 거는 칸이 없었다.
#   F4 = gnina 3 + lig_bond_len_max — 단독 신호가 있는 4개. 암기 재료였던 3개
#   (sasa, pl_min_distance, top_pocket)를 빼도 lift 가 유지되는지 묻는다.
POST_HOC_CELLS = (
    (11, 'F7', 'xgb_small_mono'), (12, 'F3', 'xgb_small_mono'),
    (13, 'F4', 'xgb_small'), (14, 'F4', 'xgb_small_mono'))
F4_EXTRA = 'lig_bond_len_max_A'
# 사후 판정 조건 변경(--post-hoc 일 때만): first 에서 선형이 k=1 동급·격차 0 으로
# 뽑혔으나 k=5 에서 B1 보다 낮았다. 규칙이 k=5 를 안 봤기 때문이다. 산출물은
# Top-5 를 내므로 k=5 도 B1 이상이어야 한다는 조건을 추가한다.
POST_HOC_AMENDMENT = (
    '2026-11-10 first(291896) 결과를 본 뒤 추가. 사전 등록 아님.',
    '칸 11~14 추가: small+mono 결합, F4(단독 신호 있는 4개).',
    f'제안 조건 추가: OOF k=5 lift({PRIMARY_THRESHOLD}Å) >= B1 k=5. '
    '선형이 k=1 만 보는 규칙에 뽑혔으나 k=5 에서 B1 에 졌기 때문.',
    '칸 1~10 은 first 와 같은 설정으로 다시 돌려 같은 폴더에서 비교한다.')
CURRENT_CELL = 7
REPRODUCE_TOL = 0.008   # 35번 dev OOF +0.0494 와의 허용 오차(시드가 다를 수 있어 느슨하게)
LINEAR_C = 1.0

PREREGISTRATION = (
    '이 실행은 test 를 열지 않는다. dev OOF 로만 잰다.',
    '칸 10개와 학습기 4종은 실행 전에 고정했다. 결과를 보고 추가·삭제하지 않는다.',
    f'단조 제약은 gnina 셋({", ".join(GNINA)})에만, 방향은 외부 지식으로 정했다.',
    f'상수 feature 는 시스템의 {CONSTANT_SHARE:.0%} 이상에서 고유값 1개인 것으로 정의한다.',
    f'동급 = OOF k=1 lift({PRIMARY_THRESHOLD}Å) >= B1 − 2·SE(B1). 우세 = B1 + 2·SE(B1) 이상.',
    '제안 = 동급 중 암기 격차 최소. 동률이면 feature 수, 그다음 학습기 단순성.',
    f'칸 {CURRENT_CELL}(F7×xgb)은 35번 dev OOF 값을 재현해야 한다(허용 {REPRODUCE_TOL}).',
    '판정은 제안이며 최종 결정은 사람이 한다.')


# ── 학습기 ──────────────────────────────────────────────────────────────────
def zscore_within(X, codes):
    """시스템 안에서 feature 를 z-score 로 바꿉니다. 표준편차 0(상수)·결측은 0.

    시스템 간 차이를 지우므로 상수 feature 는 저절로 0 이 됩니다. 학습이 아니라
    변환이라 폴드 누수가 없습니다(각 시스템은 자기 100개만 봅니다).
    """
    import numpy as np
    out = np.zeros_like(X, dtype=np.float64)
    _, starts, sizes = diagnosis.ranking.group_layout(codes)
    for s, n in zip(starts, sizes):
        sl = slice(int(s), int(s) + int(n))
        block = X[sl].astype(np.float64)
        finite = np.isfinite(block)
        cnt = finite.sum(axis=0)
        usable = cnt >= 2                      # 유한값이 2개 미만이면 분산을 못 잰다
        z = np.zeros_like(block)
        if usable.any():
            sub = block[:, usable]
            with np.errstate(invalid='ignore'):
                mu = np.nanmean(sub, axis=0)
                sd = np.nanstd(sub, axis=0)
            zs = (sub - mu) / np.where(sd > 0, sd, 1.0)
            zs[:, sd <= 0] = 0.0               # 상수 feature -> 0
            zs[~np.isfinite(zs)] = 0.0         # 결측 -> 0 (시스템 평균)
            z[:, usable] = zs
        out[sl] = z
    return out


def make_xgb(spec, feature_names, threads, seed):
    """37번과 같은 XGBRanker. 단조 제약과 깊이·트리 수만 spec 으로 바꿉니다."""
    from xgboost import XGBRanker
    kwargs = dict(
        n_estimators=spec['n_estimators'], max_depth=spec['max_depth'],
        learning_rate=spec['learning_rate'], subsample=0.8, colsample_bytree=0.8,
        tree_method='hist', n_jobs=threads, random_state=seed,
        objective='rank:ndcg', eval_metric=f'ndcg@{_matrix.TOPK}',
        lambdarank_pair_method='topk',
        lambdarank_num_pair_per_sample=max(_matrix.TOPK, 8),
        ndcg_exp_gain=False)
    if spec.get('mono'):
        kwargs['monotone_constraints'] = tuple(
            MONO_DIRECTION.get(f, 0) for f in feature_names)
    return XGBRanker(**kwargs)


def fit_predict(spec, feature_names, X_tr, rel_tr, nn_tr, codes_tr, X_va, codes_va,
                threads, seed):
    """학습기 하나를 학습해 X_va 의 점수를 돌려줍니다. 선형은 z-score 를 안에서 합니다."""
    import numpy as np
    if spec['kind'] == 'linear':
        from sklearn.linear_model import LogisticRegression
        Z_tr = zscore_within(X_tr, codes_tr)
        Z_va = zscore_within(X_va, codes_va)
        model = LogisticRegression(C=LINEAR_C, max_iter=2000, solver='lbfgs')
        model.fit(Z_tr, nn_tr.astype(np.int8))
        return model.decision_function(Z_va), {
            'coef': [round(float(c), 4) for c in model.coef_[0]],
            'intercept': round(float(model.intercept_[0]), 4)}
    model = make_xgb(spec, feature_names, threads, seed)
    model.fit(X_tr, rel_tr, qid=codes_tr)
    imp = getattr(model, 'feature_importances_', None)
    return model.predict(X_va), {
        'importance': ([round(float(v), 4) for v in imp] if imp is not None else None)}


def oof_scores(spec, feature_names, X, rel, nn, codes, fold_of, known, folds,
               threads, seed):
    """32번 train_oof 와 같은 구조. 학습기만 바꿔 끼웁니다."""
    import numpy as np
    score = np.full(X.shape[0], np.nan, dtype=np.float64)
    extras = []
    for k in folds:
        tr = (fold_of != k) & known
        va = fold_of == k
        # 라벨이 시스템 안에서 전부 같은 시스템은 순위 정보가 없으므로 학습에서 뺍니다.
        # xgb 는 등급(rel), 선형은 이진(nn) 기준으로 같은 규칙을 적용합니다.
        label_for_pairs = rel if spec['kind'] == 'xgb' else nn.astype(np.int16)
        _, dead = _train.pairable_systems(codes, label_for_pairs, tr)
        if dead.size:
            tr = tr & ~np.isin(codes, dead)
        got, extra = fit_predict(spec, feature_names, X[tr], rel[tr], nn[tr],
                                 codes[tr], X[va], codes[va], threads, seed)
        score[va] = got
        extras.append(extra)
    return score, extras


def insample_scores(spec, feature_names, X, rel, nn, codes, known, threads, seed):
    """dev 전체로 학습해 dev 를 다시 예측합니다. 성능이 아니라 암기 정도입니다."""
    import numpy as np
    keep = known.copy()
    label_for_pairs = rel if spec['kind'] == 'xgb' else nn.astype(np.int16)
    _, dead = _train.pairable_systems(codes, label_for_pairs, keep)
    if dead.size:
        keep = keep & ~np.isin(codes, dead)
    got, extra = fit_predict(spec, feature_names, X[keep], rel[keep], nn[keep],
                             codes[keep], X, codes, threads, seed)
    return got, extra


# ── 평가 ────────────────────────────────────────────────────────────────────
def evaluate(groups_by_thr, score):
    """경계별 × k별 성공률·lift·SE. 39번 함수를 그대로 씁니다."""
    out = {}
    for thr, groups in groups_by_thr.items():
        hits = contrast.hit_vectors(groups, score)
        for k in TOPK:
            out[(thr, k)] = contrast.rate_block(
                groups, hits, contrast.random_vector(groups, k), k)
    return out


def detect_constants(frame, codes, feats):
    """시스템 안에서 값이 변하지 않는 feature 를 찾습니다(실행 중 판정, 규칙은 사전 고정)."""
    import pandas as pd
    nun = frame[feats].groupby(codes).nunique(dropna=True)
    share = (nun <= 1).mean(axis=0)
    rows = [{'feature': f, 'constant_share': round(float(share[f]), 4),
             'is_constant': bool(share[f] >= CONSTANT_SHARE)} for f in feats]
    return [r['feature'] for r in rows if r['is_constant']], rows


def run(args):
    started = time.perf_counter()
    out_name = OUT_BASE + (f'_{args.tag}' if args.tag else '')
    parent = _io.safe_mkdir(BASE / OUT_KIND)
    out = _io.checked_path(parent / out_name)
    if out.exists():
        raise FileExistsError(f'기존 결과를 덮어쓰지 않습니다(--tag로 분리): {out}')
    out.mkdir()
    for name in ('tmp', 'cache'):
        _io.safe_mkdir(out / name)
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    print('OUTPUT_DIR:', out, flush=True)
    print('', flush=True)
    print('*** 사전 등록 ***', flush=True)
    for line in PREREGISTRATION:
        print(f'  - {line}', flush=True)
    print('', flush=True)

    import numpy as np
    import pandas as pd
    import xgboost
    import sklearn

    matrix_path = args.matrix / 'unified_all.parquet'
    catalog_path = args.matrix / 'feature_catalog.csv'
    for p in (matrix_path, catalog_path):
        if not p.exists():
            raise FileNotFoundError(f'입력이 없습니다: {p}')
    sources = [_io.fingerprint(matrix_path), _io.fingerprint(catalog_path)]
    print('xgboost', xgboost.__version__, '| sklearn', sklearn.__version__, flush=True)

    final_features = diagnosis.load_final_features(args.freeze_dir)
    freeze_perf = diagnosis.load_freeze_reference(args.freeze_dir)
    catalog = pd.read_csv(catalog_path).set_index('feature')
    meta_cols = ['system_id', 'model', 'seed', 'sample', 'pose_id', 'sc_rmsd',
                 'near_native', 'label_known', 'split', 'cv_fold']
    frame = pd.read_parquet(matrix_path, columns=meta_cols + catalog.index.tolist())
    frame['near_native'] = frame['near_native'].fillna(False).astype(bool)
    frame['label_known'] = frame['label_known'].fillna(False).astype(bool)
    frame = frame.sort_values(KEYS, kind='mergesort').reset_index(drop=True)
    frame['_tie'] = frame['pose_id'].map(_evaluate.tie_key)
    feats, _ = _matrix.select_features(frame, catalog, set())
    for f in GNINA + tuple(final_features):
        if f not in feats:
            raise ValueError(f'행렬에 없는 feature: {f}')

    # dev 만 씁니다.
    dev = frame[frame['split'] == 'dev'].reset_index(drop=True)
    if dev.empty:
        raise ValueError('dev 분할이 비어 있습니다.')
    codes = pd.factorize(dev['system_id'], sort=False)[0]
    if not np.all(np.diff(codes) >= 0):
        raise ValueError('dev 시스템 그룹이 연속이 아닙니다.')
    fold_of = dev['cv_fold'].astype(int).to_numpy()
    folds = sorted(int(f) for f in np.unique(fold_of))
    known = dev['label_known'].to_numpy(dtype=bool)
    sc = dev['sc_rmsd'].to_numpy(dtype=np.float64, na_value=np.nan)
    rel = _rules.relevance_from_sc(sc, _rules.BIN_SETS['asymmetric'], 'graded')
    nn2 = known & np.isfinite(sc) & (sc < PRIMARY_THRESHOLD)
    print(f'DEV: poses {len(dev)} | systems {int(np.unique(codes).size)} | '
          f'폴드 {folds}', flush=True)

    # 경계별 평가 묶음 (39번 build_groups 재사용)
    groups_by_thr = {}
    for thr in THRESHOLDS:
        g, _, _ = contrast.build_groups(dev, codes, thr)
        groups_by_thr[thr] = g
        print(f'  {thr:.1f}Å eligible {len(g)}', flush=True)

    # 상수 feature 판정
    constants, const_rows = detect_constants(dev, codes, feats)
    print(f'시스템 내 상수 feature {len(constants)}개: {constants}', flush=True)

    feature_sets = {
        'F1': [PRIMARY_BASELINE],
        'F3': list(GNINA),
        'F7': list(final_features),
        'F7C': list(final_features) + [c for c in constants if c not in final_features]}
    cells = CELLS
    if args.post_hoc:
        if F4_EXTRA not in feats:
            raise ValueError(f'F4 에 필요한 feature 가 없습니다: {F4_EXTRA}')
        feature_sets['F4'] = list(GNINA) + [F4_EXTRA]
        cells = CELLS + POST_HOC_CELLS
        print('', flush=True)
        print('*** 사후 추가 (--post-hoc) — 사전 등록 아님 ***', flush=True)
        for line in POST_HOC_AMENDMENT:
            print(f'  - {line}', flush=True)
    print('', flush=True)
    for name, fs in feature_sets.items():
        print(f'  {name:4s} {len(fs):2d}개: {", ".join(fs)}', flush=True)

    # ── 대조군 B1 — 학습 없음. 방향은 39번과 같이 dev 에서 정합니다.
    vals = {f: dev[f].to_numpy(dtype=np.float64, na_value=np.nan) for f in feats}
    direction, _ = contrast.pick_direction(dev, codes, vals, [PRIMARY_BASELINE],
                                           PRIMARY_THRESHOLD)
    b1_sign = direction[PRIMARY_BASELINE]['sign']
    b1_eval = evaluate(groups_by_thr, b1_sign * vals[PRIMARY_BASELINE])
    b1_lift = b1_eval[(PRIMARY_THRESHOLD, 1)]['lift']
    b1_se = b1_eval[(PRIMARY_THRESHOLD, 1)]['lift_se']
    on_par_floor = b1_lift - 2.0 * b1_se
    beats_floor = b1_lift + 2.0 * b1_se
    print('', flush=True)
    print(f"B1 {PRIMARY_BASELINE} ({direction[PRIMARY_BASELINE]['reading']}) "
          f"dev k=1 lift {b1_lift:+.4f} (SE {b1_se:.4f})  "
          f"동급 바닥 {on_par_floor:+.4f} / 우세 바닥 {beats_floor:+.4f}", flush=True)

    # ── 사다리 ───────────────────────────────────────────────────────────────
    result_rows, seed_rows, extra_rows = [], [], []
    cell_summary = {}
    post_hoc_ids = {c for c, _, _ in POST_HOC_CELLS}
    b1_k5 = b1_eval[(PRIMARY_THRESHOLD, 5)]['lift']
    for cell_id, fs_name, learner in cells:
        fs = feature_sets[fs_name]
        spec = LEARNERS[learner]
        X = dev[fs].to_numpy(dtype=np.float32, na_value=np.nan)
        seeds = SEEDS if spec['kind'] == 'xgb' else SEEDS[:1]   # 선형은 결정적
        t0 = time.perf_counter()
        oof_by_seed, ins_by_seed = [], []
        for seed in seeds:
            score, extras = oof_scores(spec, fs, X, rel, nn2, codes, fold_of, known,
                                       folds, args.threads, seed)
            ev = evaluate(groups_by_thr, score)
            oof_by_seed.append(ev)
            ins_score, ins_extra = insample_scores(spec, fs, X, rel, nn2, codes,
                                                   known, args.threads, seed)
            ins_ev = evaluate(groups_by_thr, ins_score)
            ins_by_seed.append(ins_ev)
            for (thr, k), blk in ev.items():
                seed_rows.append({'cell': cell_id, 'features': fs_name,
                                  'learner': learner, 'seed': seed,
                                  'threshold': thr, 'k': k,
                                  'oof_lift': blk['lift'],
                                  'insample_lift': ins_ev[(thr, k)]['lift']})
            extra_rows.append({'cell': cell_id, 'seed': seed,
                               'insample_fit': json.dumps(ins_extra, ensure_ascii=False),
                               'oof_fits': json.dumps(extras, ensure_ascii=False)[:2000]})
        elapsed = time.perf_counter() - t0
        summary = {}
        for thr in THRESHOLDS:
            for k in TOPK:
                oof = [ev[(thr, k)]['lift'] for ev in oof_by_seed]
                ins = [ev[(thr, k)]['lift'] for ev in ins_by_seed]
                mu, se = contrast.mean_se(oof)
                imu, _ = contrast.mean_se(ins)
                sys_se = oof_by_seed[0][(thr, k)]['lift_se']
                row = {'cell': cell_id, 'features': fs_name, 'n_features': len(fs),
                       'learner': learner, 'threshold': thr, 'k': k,
                       'oof_lift_mean': round(mu, 4),
                       'oof_lift_seed_se': (round(se, 5) if se is not None else None),
                       'oof_lift_system_se': sys_se,
                       'insample_lift_mean': round(imu, 4),
                       'memorization_gap': round(imu - mu, 4),
                       'seeds': len(seeds), 'elapsed_s': round(elapsed, 1)}
                result_rows.append(row)
                summary[(thr, k)] = row
        head = summary[(PRIMARY_THRESHOLD, 1)]
        cell_summary[cell_id] = head
        print(f"  칸 {cell_id:2d} {fs_name:4s}×{learner:9s} "
              f"OOF k1 {head['oof_lift_mean']:+.4f} | in-sample "
              f"{head['insample_lift_mean']:+.4f} | 격차 {head['memorization_gap']:+.4f}"
              f" | k5 {summary[(PRIMARY_THRESHOLD, 5)]['oof_lift_mean']:+.4f}"
              f" | 1Å k1 {summary[(1.0, 1)]['oof_lift_mean']:+.4f}"
              f"  ({elapsed:.0f}s)", flush=True)

    # ── 판정 ────────────────────────────────────────────────────────────────
    verdict_rows = []
    for cell_id, fs_name, learner in cells:
        head = cell_summary[cell_id]
        lift = head['oof_lift_mean']
        k5 = next(r['oof_lift_mean'] for r in result_rows
                  if r['cell'] == cell_id and r['threshold'] == PRIMARY_THRESHOLD
                  and r['k'] == 5)
        status = ('beats' if lift >= beats_floor else
                  'on_par' if lift >= on_par_floor else 'below')
        verdict_rows.append({'cell': cell_id, 'features': fs_name,
                             'n_features': head['n_features'], 'learner': learner,
                             'oof_lift_k1': lift, 'oof_lift_k5': k5,
                             'k5_ge_b1': bool(k5 >= b1_k5),
                             'memorization_gap': head['memorization_gap'],
                             'status': status,
                             'post_hoc': cell_id in post_hoc_ids})
    on_par = [r for r in verdict_rows if r['status'] in ('on_par', 'beats')]
    if args.post_hoc:
        on_par = [r for r in on_par if r['k5_ge_b1']]   # 사후 조건: k=5 도 B1 이상
    proposal = None
    if on_par:
        proposal = min(on_par, key=lambda r: (r['memorization_gap'], r['n_features'],
                                              SIMPLICITY[r['learner']]))
    ref35 = (freeze_perf.get(f'dev_in_sample|lift|{HEADLINE_RULE}|k1') or {}).get(
        'dev_oof_from_35')
    here7 = cell_summary[CURRENT_CELL]['oof_lift_mean']
    repro = {'reference_35': ref35, 'here': here7,
             'ok': (ref35 is not None and abs(here7 - float(ref35)) <= REPRODUCE_TOL)}
    gap_ref = (freeze_perf.get(f'dev_in_sample|lift|{HEADLINE_RULE}|k1') or {}).get(
        'memorization_gap')
    const_cell = cell_summary[10]
    const_delta = round(const_cell['oof_lift_mean'] - cell_summary[7]['oof_lift_mean'], 4)

    print('', flush=True)
    print('*** 판정 ***', flush=True)
    print(f"  B1 {b1_lift:+.4f}  동급 바닥 {on_par_floor:+.4f}  우세 바닥 {beats_floor:+.4f}",
          flush=True)
    print(f"  B1 k=5 {b1_k5:+.4f}" + ('  (사후 조건: k=5 >= B1 필요)' if args.post_hoc else ''),
          flush=True)
    for r in verdict_rows:
        print(f"  칸 {r['cell']:2d} {r['features']:4s}×{r['learner']:14s} "
              f"k1 {r['oof_lift_k1']:+.4f}  k5 {r['oof_lift_k5']:+.4f}"
              f"{'✓' if r['k5_ge_b1'] else '✗'}  격차 {r['memorization_gap']:+.4f}  "
              f"{r['status']}" + ('  [사후]' if r['post_hoc'] else ''), flush=True)
    print(f"  칸 7 재현: 여기 {here7:+.4f} vs 35번 {ref35}  "
          f"{'OK' if repro['ok'] else 'FAIL — 시드·폴드 차이를 확인'}", flush=True)
    print(f"  칸 10 − 칸 7 (상수 {len(constants)}개의 효과): {const_delta:+.4f}  "
          f"(SE 약 {cell_summary[7]['oof_lift_system_se']})", flush=True)
    if proposal:
        print(f"  제안: 칸 {proposal['cell']} {proposal['features']}×{proposal['learner']} "
              f"— 동급 중 암기 격차 최소 ({proposal['memorization_gap']:+.4f})", flush=True)
    else:
        print('  제안: 동급인 칸이 없다. 학습 절차 자체(목적함수·등급·폴드)를 다시 본다.',
              flush=True)
    print('  최종 결정은 사람이 합니다.', flush=True)

    # ── 출력 ────────────────────────────────────────────────────────────────
    _io.save_csv(out / 'ladder_results.csv', result_rows,
                   ('cell', 'features', 'n_features', 'learner', 'threshold', 'k',
                    'oof_lift_mean', 'oof_lift_seed_se', 'oof_lift_system_se',
                    'insample_lift_mean', 'memorization_gap', 'seeds', 'elapsed_s'))
    _io.save_csv(out / 'ladder_per_seed.csv', seed_rows,
                   ('cell', 'features', 'learner', 'seed', 'threshold', 'k',
                    'oof_lift', 'insample_lift'))
    _io.save_csv(out / 'ladder_verdict.csv', verdict_rows,
                   ('cell', 'features', 'n_features', 'learner', 'oof_lift_k1',
                    'oof_lift_k5', 'k5_ge_b1', 'memorization_gap', 'status', 'post_hoc'))
    _io.save_csv(out / 'constants_detected.csv', const_rows,
                   ('feature', 'constant_share', 'is_constant'))
    _io.save_csv(out / 'fit_details.csv', extra_rows,
                   ('cell', 'seed', 'insample_fit', 'oof_fits'))
    changed = []
    for source in sources:
        try:
            info = os.stat(source['path'])
            if (info.st_size, info.st_mtime_ns) != (source['size_bytes'],
                                                    source['mtime_ns']):
                changed.append(source['path'])
        except OSError:
            changed.append(source['path'])
    status = 'LADDER_COMPLETE' if not changed else 'CHECK_REQUIRED'
    report = {
        'version': VERSION, 'status': status, 'output_dir': str(out),
        'preregistration': list(PREREGISTRATION), 'opens_test': False,
        'question': 'B1 과 같은 성능을 내는 가장 단순한 형태는 무엇인가. '
                    '다음 단계(합의 feature)를 어떤 학습기 위에 얹을 것인가.',
        'thresholds': list(THRESHOLDS), 'primary_threshold': PRIMARY_THRESHOLD,
        'seeds': list(SEEDS), 'folds': folds,
        'feature_sets': feature_sets, 'learners': LEARNERS,
        'cells': [{'cell': c, 'features': f, 'learner': l,
                   'post_hoc': c in post_hoc_ids} for c, f, l in cells],
        'post_hoc': bool(args.post_hoc),
        'post_hoc_amendment': (list(POST_HOC_AMENDMENT) if args.post_hoc else None),
        'b1_k5': b1_k5,
        'constants': constants,
        'b1': {'feature': PRIMARY_BASELINE, 'reading': direction[PRIMARY_BASELINE]['reading'],
               'lift_k1': b1_lift, 'se': b1_se,
               'eval': {f'{thr}|k{k}': v for (thr, k), v in b1_eval.items()},
               'on_par_floor': round(on_par_floor, 4),
               'beats_floor': round(beats_floor, 4)},
        'reproduction_cell7': repro,
        'memorization_gap_reference_37': gap_ref,
        'constants_effect_cell10_minus_cell7': const_delta,
        'verdict': {'rows': verdict_rows, 'proposal': proposal,
                    'decided_by_human': True},
        'matrix': str(args.matrix), 'freeze_dir': str(args.freeze_dir),
        'sources': sources,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'support_sha256': {_t39_path.name: hashlib.sha256(_t39_path.read_bytes()).hexdigest()},
        'python': sys.executable, 'xgboost': xgboost.__version__,
        'sklearn': sklearn.__version__,
        'changed_sources': changed,
        'elapsed_seconds': time.perf_counter() - started,
        'limitations': [
            'dev OOF 의 lift 검출 한계는 약 0.014(2·SE). 그보다 작은 차이는 "같다"로 읽는다.',
            '선형 학습기는 이진 2Å 라벨로 학습하고 xgb 는 등급 라벨로 학습한다. '
            '라벨 차이도 변수이므로 선형이 지면 라벨 때문인지 형태 때문인지 가리지 못한다.',
            '단조 제약은 gnina 셋에만 걸었다. 다른 feature 의 방향은 외부 지식이 없다.',
            'test 를 열지 않았으므로 제안은 dev 안에서의 상대 비교다.']}
    _io.write_json(out / 'ladder_report.json', report)
    _io.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': status, 'output_dir': str(out),
        'proposal_cell': (proposal['cell'] if proposal else None),
        'reproduction_ok': repro['ok'], 'sources_unchanged': not changed,
        'elapsed_seconds': round(time.perf_counter() - started, 2)})
    print('', flush=True)
    print(f'RUN_COMPLETE — {time.perf_counter() - started:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='feature 집합 × 학습기 사다리를 dev OOF 로 재고 가장 단순한 동급 형태를 제안한다.')
    parser.add_argument('--matrix', type=Path, default=DEFAULT_MATRIX)
    parser.add_argument('--freeze-dir', type=Path, default=DEFAULT_FREEZE)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--post-hoc', action='store_true',
                        help='first 결과를 본 뒤 추가한 칸 11~14 와 k=5 조건을 켭니다. '
                             '사전 등록이 아니며 보고서에 그렇게 표시됩니다.')
    args = parser.parse_args()
    args.matrix = args.matrix.absolute()
    args.freeze_dir = args.freeze_dir.absolute()
    run(args)


if __name__ == '__main__':
    main()
