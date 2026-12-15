#!/usr/bin/env python3
"""다음 사이클 2단계. "굳힌 모델이 기존 점수 하나보다 나은가"를 test 에서 판정합니다.

**학습이 없습니다. 추출도 없습니다.** 통합 행렬과 37번이 굳힌 model.json 만 읽습니다.

왜 이걸 먼저 하는가

    35·37·38번은 전부 **무작위**만 대조군으로 썼다. 무작위는 너무 약한 기준선이다.
    "scoring function 을 만들었다"고 말하려면 최소한 **자기 입력 중 가장 센 하나**
    보다 나아야 한다. 그 비교를 test 에서 한 번도 하지 않았다.

    로컬 예비 계산(2026-11-09)에서 affinity_score_only 단독이 test 에서
    k=1 +0.0382 / k=3 +0.0347 / k=5 +0.0277 로, 굳힌 모델(+0.0324 / +0.0249 /
    +0.0191)보다 **세 지점 전부 높게** 나왔다. 차이는 4~7 타깃으로 잡음 범위이나
    방향이 일치하고 dev 에서는 반대였다. 짝지은 검정으로 확정해야 한다.

    여기서 "모델 기여 없음"이 나오면 **39번 pose 간 거리 추출보다 먼저 고칠 것이
    있다**는 뜻이므로, 다음 사이클의 순서가 바뀐다.

같이 재는 것 — 지표 포화

    무작위가 이미 Top-5 에서 0.8985 를 맞힌다. 여백이 10.15%p 뿐이라 어떤 방법도
    작은 숫자만 낸다. sc_rmsd 는 행렬에 이미 있으므로 **경계를 조여 다시 재는 데
    추출도 학습도 필요 없다.** 1.0Å 에서 여백이 약 2배, 0.5Å 에서 약 3배다.

    등급 경계가 ((1.0, 11), (2.0, 10), (3.0, 2), (5.0, 1)) 이므로 이 모델은
    sc_rmsd < 1.0 을 최고 등급으로 **학습했다.** 그런데 1.0Å 에서 평가한 적이 없다.

재는 것 네 가지

  (1) 경계별 × 점수원별 × k별 성공률과 lift (규칙 A)
      점수원 = 무작위 / 굳힌 모델 / 주 대조군 B1·B2 / 참고용 단독 전부
  (2) 모델 vs B1, 모델 vs B2 짝지은 McNemar 정확검정 (test)
  (3) 여백과 회수율 — 경계가 포화하는지
  (4) 공통 부분집합(가장 엄한 경계의 eligible)에서 경계별 비교
      경계마다 eligible 이 달라지므로 이것 없이는 경계 간 비교가 불가능하다

출력: out/contrast/39_run_contrast[_TAG]/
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
import time

# 38번을 통해 37·36·35·34~28번까지 불러옵니다(측정 코드를 그대로 씁니다).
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
_train = _paths.load_src('train')
_t38_path = _paths.locate('38_rank_diagnosis.py')
_tspec = importlib.util.spec_from_file_location('diagnosis_support', _t38_path)
diagnosis = importlib.util.module_from_spec(_tspec)
_tspec.loader.exec_module(diagnosis)

VERSION = 'baseline_contrast_0.1.0'
OUT_KIND = 'contrast'
OUT_BASE = '39_run_contrast'
KEYS = _matrix.KEYS
BASE = _matrix.BASE
DEFAULT_MATRIX = _matrix.DEFAULT_MATRIX
DEFAULT_FREEZE = diagnosis.DEFAULT_FREEZE
RULES = _evaluate.RULES
HEADLINE_RULE = _evaluate.HEADLINE_RULE
TOPK = (1, 3, 5)

# ── 사전 등록 상수. 실행 후 바꾸지 않습니다. ─────────────────────────────────
# 주 경계는 과제가 준 값입니다. 나머지는 추가 보고이며 과제를 바꾸지 않습니다.
PRIMARY_THRESHOLD = 2.0
THRESHOLDS = (2.0, 1.5, 1.0, 0.5)
# 주 대조군 둘. 실행 전에 이름을 못 박습니다.
#   B1 은 외부 근거로 고릅니다 — gnina/vina 가 결합 친화도를 재려고 만든 점수이며,
#      "기존 도구보다 나은가"라는 질문에 답하는 유일한 대조군입니다.
#   B2 는 dev 에서 고릅니다 — 단독 성적 1위. 어느 feature 인지는 실행 중에 정해집니다.
PRIMARY_BASELINE = 'affinity_score_only'
SECONDARY_BASELINE_RULE = 'dev 단독 ruleA k=1 lift 최고 (B1 제외)'
# 방향(부호)은 dev 주 경계에서 한 번만 정하고 test 와 다른 경계에 그대로 씁니다.
DIRECTION_SPLIT = 'dev'
# 짝지은 검정의 유의수준. 양측.
ALPHA = 0.05
# 결측 처리. 35번과 같습니다(점수 -inf = 최하위). 주 대조군만 민감도를 함께 봅니다.
NAN_POLICY = 'worst'
# 로컬 예비 계산값. 서버에서 이 값이 재현되지 않으면 코드가 달라진 것입니다.
LOCAL_REFERENCE = {
    'test|random|k1': 0.7139, 'test|random|k3': 0.8539, 'test|random|k5': 0.8985,
    'test|B1|lift|k1': 0.0382, 'test|B1|lift|k3': 0.0347, 'test|B1|lift|k5': 0.0277,
    'dev|B1|lift|k1': 0.0331,
    'eligible|dev': 2877, 'eligible|test': 718}
LOCAL_TOL = 0.0025
ELIGIBLE_TOL = 0

PREREGISTRATION = (
    '이 실행은 학습하지 않고 아무 설정도 고르지 않는다. 측정만 한다.',
    f'주 대조군 B1 = {PRIMARY_BASELINE} (외부 근거: 결합 친화도를 재려고 만든 점수).',
    f'주 대조군 B2 = {SECONDARY_BASELINE_RULE} (dev 에서 고른다).',
    '나머지 단독 feature 는 참고용이며 채택 후보가 아니다. N개 중 최대값은 '
    '부풀려지므로 sigma*sqrt(2 ln N) 을 함께 보고한다.',
    f'각 feature 의 방향(부호)은 {DIRECTION_SPLIT} 주 경계에서 정하고 '
    f'다른 경계와 test 에 그대로 적용한다.',
    f'결측은 최하위로 보낸다(35번과 동일). 주 대조군만 민감도를 함께 본다.',
    f'주 경계는 {PRIMARY_THRESHOLD}Å(과제 기준). 나머지는 추가 보고이며 '
    f'과제 정의를 바꾸지 않는다.',
    '경계마다 eligible 집합이 달라지므로 경계 간 lift 를 직접 비교하지 않는다. '
    '가장 엄한 경계의 eligible 로 고정한 공통 부분집합에서도 함께 낸다.',
    'dev 의 굳힌 모델 점수는 in-sample 이므로 단독 대조군과 비교하지 않는다. '
    'dev 는 방향 결정과 단독 성적에만 쓰고 판정은 test 에서 한다.',
    f'짝지은 비교는 McNemar 정확검정, 양측 alpha={ALPHA}. 사전 고정.',
    '판정은 제안이며 최종 결정은 사람이 한다.')


# ── 통계 ────────────────────────────────────────────────────────────────────
# ---- 공통 모듈에서 가져옵니다 (Phase 3) ----
# 아래 이름들은 원래 이 파일에 있던 코드입니다. common/ 으로 옮기고 호환을 위해
# 같은 이름을 남깁니다. 부르는 쪽 코드는 바뀌지 않았습니다.
_evaluate = _paths.load_common('evaluate')
mean_se = _evaluate.mean_se
mcnemar_exact = _evaluate.mcnemar_exact
rate_block = _evaluate.rate_block
# ---- 여기까지 ----


def selection_inflation(se, n_candidates):
    """후보 N개 중 최대값이 중앙값보다 얼마나 부풀려지는지(사다리 꼭대기의 환상).

    36번에서 쓴 것과 같은 식입니다. 기준은 **평균의 표준오차**입니다.
    """
    if se is None or n_candidates < 2:
        return None
    return round(float(se) * math.sqrt(2.0 * math.log(n_candidates)), 5)


# ── 평가 ────────────────────────────────────────────────────────────────────
def hit_vectors(groups, score, topk=TOPK):
    """시스템별 성공 여부를 규칙 x k 로 모읍니다.

    정렬과 규칙 적용은 32번 함수를 그대로 써서 35·38번과 의미가 같게 합니다.
    결측은 -inf 로 보내 최하위가 됩니다(NAN_POLICY='worst').
    """
    import numpy as np
    kmax = max(topk)
    out = {(r, k): np.zeros(len(groups), dtype=bool) for r in RULES for k in topk}
    for gi, g in enumerate(groups):
        chunk = score[g['start']:g['start'] + g['size']]
        chunk = np.where(np.isnan(chunk), -np.inf, chunk)
        order = np.lexsort((g['tie'], -chunk))
        got = _evaluate.hits_from_order(g, order, topk, kmax)
        for key, val in got.items():
            out[key][gi] = bool(val)
    return out


def random_vector(groups, k):
    """시스템별 해석식 무작위 성공확률. (n+1)/(m+1) 계열과 같은 출처입니다."""
    import numpy as np
    return np.array([g['rand'][k] for g in groups], dtype='float64')


# ── 입력 ────────────────────────────────────────────────────────────────────
def build_groups(frame, codes, threshold):
    """경계를 바꿔 near_native 를 다시 자르고 시스템 묶음을 다시 만듭니다.

    near_native 는 **label_known 이고 sc_rmsd < threshold** 로 정의합니다.
    결측 라벨은 '아니다'가 아니라 '모른다'이지만, 24번의 엄격 규칙과 같게
    near-native 로 세지 않습니다. 경계를 조이면 모르는 쪽의 비중이 상대적으로
    커지므로 결측 수를 함께 보고합니다.
    """
    import numpy as np
    sc = frame['sc_rmsd'].to_numpy(dtype=np.float64, na_value=np.nan)
    known = frame['label_known'].to_numpy(dtype=bool)
    nn = known & np.isfinite(sc) & (sc < float(threshold))
    work = frame.copy()
    work['near_native'] = nn
    groups = _train.group_randoms(_train.prepare_groups(work, codes), TOPK)
    return groups, int(nn.sum()), int((~known).sum())


def pick_direction(frame, codes, feature_values, features, threshold):
    """각 feature 의 부호를 dev 주 경계에서 정합니다. 사전 등록한 규칙입니다.

    규칙 A, k=1 의 lift 가 큰 쪽을 고르고 동점이면 +1 입니다.
    선택은 **dev 에서만** 하며 test 에는 그대로 적용합니다.
    """
    import numpy as np
    groups, _, _ = build_groups(frame, codes, threshold)
    rand1 = random_vector(groups, 1)
    chosen = {}
    for name in features:
        best = None
        for sign in (1.0, -1.0):
            hits = hit_vectors(groups, sign * feature_values[name], (1,))
            lift, _ = mean_se(hits[(HEADLINE_RULE, 1)].astype('float64') - rand1)
            if best is None or lift > best[1] + 1e-12:
                best = (sign, float(lift))
        chosen[name] = {'sign': best[0], 'dev_lift_k1': round(best[1], 4),
                        'reading': ('높을수록 좋다' if best[0] > 0 else '낮을수록 좋다')}
    return chosen, len(groups)


def run(args):
    """경계별로 굳힌 모델과 단독 대조군을 같은 시스템 위에서 짝지어 비교합니다."""
    started = time.perf_counter()
    if not args.reuse_test:
        print('이 실행은 test 를 다시 엽니다. --reuse-test 를 직접 적어 주세요.',
              file=sys.stderr)
        print('test 는 이미 35·36·38번에서 열렸습니다. 이번이 네 번째입니다.',
              file=sys.stderr)
        print('여기서는 아무 설정도 고르지 않으므로 선택 편향이 늘지 않지만, '
              '횟수는 기록에 남겨야 합니다.', file=sys.stderr)
        raise SystemExit(2)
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

    matrix_path = args.matrix / 'unified_all.parquet'
    catalog_path = args.matrix / 'feature_catalog.csv'
    for p in (matrix_path, catalog_path):
        if not p.exists():
            raise FileNotFoundError(f'입력이 없습니다: {p}')
    sources = [_io.fingerprint(matrix_path), _io.fingerprint(catalog_path)]
    print('xgboost', xgboost.__version__, flush=True)

    final_features = diagnosis.load_final_features(args.freeze_dir)
    freeze_perf = diagnosis.load_freeze_reference(args.freeze_dir)
    print(f'굳힌 모델의 feature {len(final_features)}개: '
          f"{', '.join(final_features)}", flush=True)

    catalog = pd.read_csv(catalog_path).set_index('feature')
    meta_cols = ['system_id', 'model', 'seed', 'sample', 'pose_id', 'sc_rmsd',
                 'near_native', 'label_known', 'split', 'cv_fold']
    frame = pd.read_parquet(matrix_path, columns=meta_cols + catalog.index.tolist())
    frame['near_native'] = frame['near_native'].fillna(False).astype(bool)
    frame['label_known'] = frame['label_known'].fillna(False).astype(bool)
    frame = frame.sort_values(KEYS, kind='mergesort').reset_index(drop=True)
    frame['_tie'] = frame['pose_id'].map(_evaluate.tie_key)

    feats, _ = _matrix.select_features(frame, catalog, set())
    missing = sorted(set(final_features) - set(feats))
    if missing:
        raise ValueError(f'현재 행렬에 없는 feature: {missing}')
    if PRIMARY_BASELINE not in feats:
        raise ValueError(f'주 대조군 {PRIMARY_BASELINE} 이 행렬에 없습니다.')
    print(f'참고용 단독 후보 {len(feats)}개 (주 대조군 둘 포함)', flush=True)

    parts = {}
    for name in ('dev', 'test'):
        sub = frame[frame['split'] == name].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f'{name} 분할이 비어 있습니다.')
        codes = pd.factorize(sub['system_id'], sort=False)[0]
        if not np.all(np.diff(codes) >= 0):
            raise ValueError(f'{name} 시스템 그룹이 연속이 아닙니다.')
        parts[name] = {
            'frame': sub, 'codes': codes,
            'X': sub[final_features].to_numpy(dtype=np.float32, na_value=np.nan),
            'vals': {f: sub[f].to_numpy(dtype=np.float64, na_value=np.nan)
                     for f in feats}}
        print(f'{name.upper()}: poses {len(sub)} | '
              f'systems {int(np.unique(codes).size)}', flush=True)

    # ── 방향을 dev 주 경계에서 한 번만 정합니다 ─────────────────────────────
    print('', flush=True)
    print(f'방향 결정: {DIRECTION_SPLIT} {PRIMARY_THRESHOLD}Å, 규칙 A k=1 lift 기준',
          flush=True)
    directions, dev_elig_primary = pick_direction(
        parts['dev']['frame'], parts['dev']['codes'], parts['dev']['vals'],
        feats, PRIMARY_THRESHOLD)
    # B1 은 이름을 미리 못 박았으므로 B2 는 B1 을 뺀 나머지에서 고릅니다.
    # (B1 이 dev 단독 1위이기도 하면 두 대조군이 같은 feature 가 되어 무의미합니다.)
    secondary = max((f for f in feats if f != PRIMARY_BASELINE),
                    key=lambda f: directions[f]['dev_lift_k1'])
    dev_ladder = sorted(feats, key=lambda f: -directions[f]['dev_lift_k1'])
    print(f'  B1 = {PRIMARY_BASELINE} '
          f"({directions[PRIMARY_BASELINE]['reading']}, "
          f"dev k=1 {directions[PRIMARY_BASELINE]['dev_lift_k1']:+.4f})", flush=True)
    print(f'  B2 = {secondary} '
          f"({directions[secondary]['reading']}, "
          f"dev k=1 {directions[secondary]['dev_lift_k1']:+.4f})  <- dev 단독 1위",
          flush=True)
    print('  dev 단독 상위 8개:', flush=True)
    for name in dev_ladder[:8]:
        print(f"    {name:32s} {directions[name]['dev_lift_k1']:+.4f}  "
              f"{directions[name]['reading']}", flush=True)

    # ── 단조성 점검 — 원시값 줄세우기 vs 32번의 단독 학습 ───────────────────
    # 32번의 single_feature.csv 는 feature 하나로 **학습한** 성적입니다. 여기서
    # 재는 것은 **원시값으로 줄세운** 성적입니다. 둘이 크게 다르면 그 feature 는
    # 단조가 아닙니다(이상 범위가 있어서 높을수록/낮을수록이 아님).
    # 그런 feature 는 원시값 줄세우기가 과소평가하므로 대조군으로 쓸 때 주의해야
    # 하고, 다음 단계(학습 절차 사다리)에서 어디를 볼지도 여기서 정해집니다.
    mono_rows = []
    sel_single = Path(args.selection_dir) / 'single_feature.csv'
    if sel_single.exists():
        trained = pd.read_csv(sel_single).set_index('feature')
        col = f'lift|{HEADLINE_RULE}|k1'
        if col in trained.columns:
            for name in feats:
                if name not in trained.index:
                    continue
                tv = float(trained.loc[name, col])
                rv = float(directions[name]['dev_lift_k1'])
                mono_rows.append({
                    'feature': name, 'raw_rank_dev_lift_k1': round(rv, 4),
                    'trained_single_dev_lift_k1': round(tv, 4),
                    'gap_trained_minus_raw': round(tv - rv, 4),
                    'likely_non_monotone': bool(tv - rv >= 0.01),
                    'in_final_7': name in final_features})
            mono_rows.sort(key=lambda r: -r['gap_trained_minus_raw'])
            flagged = [r['feature'] for r in mono_rows if r['likely_non_monotone']]
            print('', flush=True)
            print('단조성 점검 — 32번 단독 학습 vs 여기 원시값 줄세우기 (dev k=1)',
                  flush=True)
            for r in mono_rows[:6]:
                print(f"  {r['feature']:32s} 학습 {r['trained_single_dev_lift_k1']:+.4f} "
                      f"/ 원시 {r['raw_rank_dev_lift_k1']:+.4f} "
                      f"= 차이 {r['gap_trained_minus_raw']:+.4f}"
                      + ('   단조 아님으로 보임' if r['likely_non_monotone'] else ''),
                      flush=True)
            print(f'  단조가 아닐 가능성: {len(flagged)}개 — {flagged[:6]}', flush=True)
            b1_gap = next((r['gap_trained_minus_raw'] for r in mono_rows
                           if r['feature'] == PRIMARY_BASELINE), None)
            print(f'  B1({PRIMARY_BASELINE}) 의 차이 {b1_gap}: 0 에 가까우면 '
                  f'원시값 줄세우기가 공정한 대조군이다', flush=True)
    else:
        print('', flush=True)
        print(f'단조성 점검 건너뜀 — {sel_single} 가 없습니다 (참고용이라 계속합니다)',
              flush=True)

    # ── 굳힌 모델 ───────────────────────────────────────────────────────────
    model_path = Path(args.freeze_dir) / 'model.json'
    if not model_path.exists():
        raise FileNotFoundError(f'굳힌 모델이 없습니다: {model_path}')
    booster = xgboost.Booster()
    booster.load_model(str(model_path))
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    test_score = booster.predict(xgboost.DMatrix(parts['test']['X']))
    dev_score_in_sample = booster.predict(xgboost.DMatrix(parts['dev']['X']))
    seed_paths = sorted(Path(args.freeze_dir).glob('model_seed*.json'))
    seed_scores = {}
    for p in seed_paths:
        b = xgboost.Booster()
        b.load_model(str(p))
        seed_scores[p.stem] = b.predict(xgboost.DMatrix(parts['test']['X']))
    print('', flush=True)
    print(f'굳힌 모델 {model_path.name} (sha256 {model_sha[:12]}…), '
          f'시드별 모델 {len(seed_scores)}개', flush=True)

    # ── 경계별 측정 ─────────────────────────────────────────────────────────
    summary_rows, paired_rows, headroom_rows, single_rows = [], [], [], []
    per_threshold = {}
    strict = min(THRESHOLDS)
    strict_groups, _, _ = build_groups(parts['test']['frame'],
                                       parts['test']['codes'], strict)
    common_ids = set(str(g['system_id']) for g in strict_groups)
    common_rows = []
    eligible_trace = []

    def block(groups, score, rule=HEADLINE_RULE):
        hits = hit_vectors(groups, score)
        return hits, {k: rate_block(groups, hits,
                                    random_vector(groups, k), k, rule)
                      for k in TOPK}

    for thr in THRESHOLDS:
        tag = f'{thr:.1f}'
        node = {'threshold': thr}
        for split in ('dev', 'test'):
            groups, n_nn, n_unknown = build_groups(
                parts[split]['frame'], parts[split]['codes'], thr)
            n_sys = len(groups)
            eligible_trace.append({'threshold': thr, 'split': split,
                                   'eligible_systems': n_sys,
                                   'near_native_poses': n_nn,
                                   'label_unknown_poses': n_unknown})
            rnd = {k: float(random_vector(groups, k).mean()) for k in TOPK}
            headroom_rows.append({
                'threshold': thr, 'split': split, 'eligible_systems': n_sys,
                'random_k1': round(rnd[1], 4), 'random_k3': round(rnd[3], 4),
                'random_k5': round(rnd[5], 4),
                'headroom_k5': round(1.0 - rnd[5], 4),
                'headroom_targets_k5': round((1.0 - rnd[5]) * n_sys, 1)})

            # 단독 전부 (참고용). 방향은 dev 주 경계에서 정한 것을 씁니다.
            lifts = {}
            hit_store = {}
            for name in feats:
                sign = directions[name]['sign']
                hits, blocks = block(groups, sign * parts[split]['vals'][name])
                lifts[name] = {k: blocks[k]['lift'] for k in TOPK}
                if name in (PRIMARY_BASELINE, secondary):
                    hit_store[name] = hits
                    for k in TOPK:
                        label = 'B1' if name == PRIMARY_BASELINE else 'B2'
                        summary_rows.append({
                            'threshold': thr, 'split': split,
                            'source': f'{label}|{name}', 'role': 'primary_baseline',
                            'k': k, **blocks[k]})
                single_rows.append({
                    'threshold': thr, 'split': split, 'feature': name,
                    'sign': directions[name]['sign'],
                    'reading': directions[name]['reading'],
                    'in_final_7': name in final_features,
                    'lift_k1': lifts[name][1], 'lift_k3': lifts[name][3],
                    'lift_k5': lifts[name][5],
                    'lift_se_k1': blocks[1]['lift_se']})
            for k in TOPK:
                summary_rows.append({
                    'threshold': thr, 'split': split, 'source': 'random',
                    'role': 'control', 'k': k, 'rate': round(rnd[k], 4),
                    'lift': 0.0, 'lift_se': None,
                    'hits': None, 'systems': n_sys})

            # 참고용 N개 중 최대값의 부풀림
            se_list = [r['lift_se_k1'] for r in single_rows
                       if r['threshold'] == thr and r['split'] == split
                       and r['lift_se_k1'] is not None]
            typ_se = float(np.median(se_list)) if se_list else None
            node[f'{split}|inflation_k1'] = selection_inflation(typ_se, len(feats))
            node[f'{split}|typical_se_k1'] = (round(typ_se, 5)
                                              if typ_se is not None else None)
            node[f'{split}|best_single_k1'] = max(
                lifts, key=lambda f: lifts[f][1])
            node[f'{split}|best_single_lift_k1'] = max(
                lifts[f][1] for f in lifts)

            if split == 'test':
                m_hits, m_blocks = block(groups, test_score)
                for k in TOPK:
                    summary_rows.append({
                        'threshold': thr, 'split': split,
                        'source': 'frozen_model|designated', 'role': 'product',
                        'k': k, **m_blocks[k]})
                seed_lifts = {k: [] for k in TOPK}
                for nm, sc in seed_scores.items():
                    _, sb = block(groups, sc)
                    for k in TOPK:
                        seed_lifts[k].append(sb[k]['lift'])
                for k in TOPK:
                    mu, se = mean_se(seed_lifts[k]) if seed_lifts[k] else (None, None)
                    summary_rows.append({
                        'threshold': thr, 'split': split,
                        'source': 'frozen_model|seed_mean', 'role': 'context',
                        'k': k, 'rate': None,
                        'lift': (round(mu, 4) if mu is not None else None),
                        'lift_se': (round(se, 5) if se is not None else None),
                        'hits': None, 'systems': n_sys})
                # 짝지은 비교 — 같은 시스템 위에서
                for label, name in (('B1', PRIMARY_BASELINE), ('B2', secondary)):
                    for k in TOPK:
                        mv = m_hits[(HEADLINE_RULE, k)]
                        bv = hit_store[name][(HEADLINE_RULE, k)]
                        b = int(np.sum(bv & ~mv))      # 대조군만 성공
                        c = int(np.sum(mv & ~bv))      # 모델만 성공
                        test_stat = mcnemar_exact(b, c)
                        diff, diff_se = mean_se(mv.astype('float64')
                                                - bv.astype('float64'))
                        paired_rows.append({
                            'threshold': thr, 'k': k,
                            'comparison': f'frozen_model vs {label}|{name}',
                            'model_hits': int(mv.sum()),
                            'baseline_hits': int(bv.sum()),
                            'baseline_only': test_stat['b'],
                            'model_only': test_stat['c'],
                            'n_discordant': test_stat['n_discordant'],
                            'diff_targets': int(mv.sum()) - int(bv.sum()),
                            'diff_rate': round(float(diff), 4),
                            'diff_se': (round(float(diff_se), 5)
                                        if diff_se is not None else None),
                            'p_value': test_stat['p_value'],
                            'significant': bool(test_stat['p_value'] < ALPHA),
                            'systems': n_sys})
                # 회수율
                for k in TOPK:
                    head = 1.0 - rnd[k]
                    node[f'recovered_share_k{k}'] = (
                        round(m_blocks[k]['lift'] / head, 4) if head > 0 else None)
                # 공통 부분집합
                keep = [i for i, g in enumerate(groups)
                        if str(g['system_id']) in common_ids]
                sub_groups = [groups[i] for i in keep]
                if sub_groups:
                    _, cb = block(sub_groups, test_score)
                    cb1_hits, cb1 = block(
                        sub_groups,
                        directions[PRIMARY_BASELINE]['sign']
                        * parts['test']['vals'][PRIMARY_BASELINE])
                    for k in TOPK:
                        common_rows.append({
                            'threshold': thr, 'systems': len(sub_groups), 'k': k,
                            'random': round(float(
                                random_vector(sub_groups, k).mean()), 4),
                            'model_rate': cb[k]['rate'],
                            'model_lift': cb[k]['lift'],
                            'B1_rate': cb1[k]['rate'],
                            'B1_lift': cb1[k]['lift'],
                            'model_minus_B1': round(cb[k]['lift']
                                                    - cb1[k]['lift'], 4)})
            else:
                _, d_blocks = block(groups, dev_score_in_sample)
                for k in TOPK:
                    summary_rows.append({
                        'threshold': thr, 'split': split,
                        'source': 'frozen_model|dev_IN_SAMPLE',
                        'role': 'not_comparable', 'k': k, **d_blocks[k]})
        per_threshold[tag] = node

    # ── 결측 민감도 (주 대조군, 주 경계, test) ───────────────────────────────
    nan_rows = []
    groups_primary, _, _ = build_groups(parts['test']['frame'],
                                        parts['test']['codes'], PRIMARY_THRESHOLD)
    base_vals = parts['test']['vals'][PRIMARY_BASELINE]
    sign = directions[PRIMARY_BASELINE]['sign']
    finite = base_vals[np.isfinite(base_vals)]
    fill_options = (('worst', None),
                    ('best', None),
                    ('median', float(np.median(finite)) if finite.size else 0.0))
    for policy, med in fill_options:
        v = base_vals.copy()
        if policy == 'worst':
            score = sign * v                      # NaN 은 hit_vectors 가 -inf 처리
        else:
            fill = (np.nanmax(finite) if (policy == 'best' and sign > 0)
                    else np.nanmin(finite) if policy == 'best'
                    else med)
            v = np.where(np.isfinite(v), v, fill)
            score = sign * v
        _, nb = block(groups_primary, score)
        nan_rows.append({'policy': policy,
                         'lift_k1': nb[1]['lift'], 'lift_k3': nb[3]['lift'],
                         'lift_k5': nb[5]['lift']})

    # ── 자기 점검 ───────────────────────────────────────────────────────────
    checks = []

    def record(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        print(f"  [{'OK ' if ok else 'FAIL'}] {name} — {detail}", flush=True)

    print('', flush=True)
    print('*** 자기 점검 ***', flush=True)
    primary = per_threshold[f'{PRIMARY_THRESHOLD:.1f}']

    def pull(split, source, k, field='lift'):
        for r in summary_rows:
            if (r['threshold'] == PRIMARY_THRESHOLD and r['split'] == split
                    and r['source'].startswith(source) and r['k'] == k):
                return r[field]
        return None

    elig = {(r['split']): r['eligible_systems'] for r in eligible_trace
            if r['threshold'] == PRIMARY_THRESHOLD}
    for split in ('dev', 'test'):
        want = LOCAL_REFERENCE[f'eligible|{split}']
        got = elig.get(split)
        record(f'{split} eligible @{PRIMARY_THRESHOLD}Å',
               got == want, f'{got} (기대 {want})')
    for k in TOPK:
        want = LOCAL_REFERENCE[f'test|random|k{k}']
        got = pull('test', 'random', k, 'rate')
        record(f'test 무작위 k={k}', got is not None and abs(got - want) <= LOCAL_TOL,
               f'{got} (기대 {want})')
    for k in TOPK:
        want = LOCAL_REFERENCE[f'test|B1|lift|k{k}']
        got = pull('test', 'B1', k)
        record(f'test B1 단독 lift k={k}',
               got is not None and abs(got - want) <= LOCAL_TOL,
               f'{got:+.4f} (로컬 예비 계산 {want:+.4f})')
    got = pull('dev', 'B1', 1)
    want = LOCAL_REFERENCE['dev|B1|lift|k1']
    record('dev B1 단독 lift k=1',
           got is not None and abs(got - want) <= LOCAL_TOL,
           f'{got:+.4f} (로컬 예비 계산 {want:+.4f})')
    ref37 = (freeze_perf.get(f'test|lift|{HEADLINE_RULE}|k1') or {}).get(
        'designated_seed')
    here37 = pull('test', 'frozen_model|designated', 1)
    if ref37 is None:
        record('37번 보고와 대조', False, 'provenance.json 에 기준값이 없습니다')
    else:
        record('37번 보고와 대조',
               here37 is not None and abs(here37 - float(ref37)) <= 1e-3,
               f'{here37:+.4f} vs 37번 {float(ref37):+.4f}')
    mono = all(a['eligible_systems'] >= b['eligible_systems']
               for split in ('dev', 'test')
               for a, b in zip([r for r in eligible_trace if r['split'] == split],
                               [r for r in eligible_trace
                                if r['split'] == split][1:]))
    record('경계를 조이면 eligible 단조 감소', mono,
           ' / '.join(f"{r['threshold']}Å {r['split']} {r['eligible_systems']}"
                      for r in eligible_trace))
    want_common = next(r['eligible_systems'] for r in eligible_trace
                       if r['threshold'] == strict and r['split'] == 'test')
    got_common = {r['systems'] for r in common_rows}
    record('공통 부분집합이 모든 경계에서 같은 시스템 집합',
           got_common == {want_common},
           f'{sorted(got_common)} (가장 엄한 경계 {strict}Å 의 test eligible '
           f'{want_common})')
    nan_spread = (max(r['lift_k1'] for r in nan_rows)
                  - min(r['lift_k1'] for r in nan_rows))
    record('결측 처리 민감도가 작다', nan_spread <= 0.01,
           f'B1 k=1 lift 폭 {nan_spread:.4f} (정책 3가지)')
    failed = [c['check'] for c in checks if not c['ok']]
    if failed and not args.skip_local_check:
        raise ValueError('자기 점검 실패: ' + ' / '.join(failed))

    # ── 판정 제안 ───────────────────────────────────────────────────────────
    verdict_reasons = []
    beats, loses, undecided = 0, 0, 0
    for k in TOPK:
        row = next(r for r in paired_rows
                   if r['threshold'] == PRIMARY_THRESHOLD and r['k'] == k
                   and r['comparison'].endswith(PRIMARY_BASELINE))
        if row['significant']:
            if row['diff_targets'] > 0:
                beats += 1
            else:
                loses += 1
        else:
            undecided += 1
        verdict_reasons.append(
            f"k={k}: 모델 {row['model_hits']} vs B1 {row['baseline_hits']} "
            f"({row['diff_targets']:+d} 타깃), 불일치 {row['n_discordant']}개 "
            f"(대조군만 {row['baseline_only']} / 모델만 {row['model_only']}), "
            f"p={row['p_value']:.4f}"
            + ('  유의' if row['significant'] else '  유의하지 않음'))
    if beats == len(TOPK):
        side = 'model_contributes'
        recommend = ('모델이 기존 점수 단독보다 유의하게 낫다. '
                     '다음 사이클(합의 feature·선택 규칙)을 계획대로 진행한다.')
    elif loses >= 1 and beats == 0:
        side = 'model_does_not_contribute'
        recommend = ('모델이 기존 점수 단독에 유의하게 진다. '
                     'feature 를 더 넣기 전에 학습 절차부터 고쳐야 한다 '
                     '(단독 -> 단독 학습 -> gnina 3개 -> 7개 사다리).')
    else:
        side = 'undecided'
        recommend = ('모델이 단독 대비 우위를 입증하지 못했다(유의하지 않음). '
                     '"무작위보다 낫다"만으로 scoring function 을 주장할 수 없으므로 '
                     '학습 절차 사다리를 먼저 돌려 원인을 가리는 것이 맞다.')
    best_thr = max(
        THRESHOLDS,
        key=lambda t: next(r['lift'] for r in summary_rows
                           if r['threshold'] == t and r['split'] == 'test'
                           and r['source'] == 'frozen_model|designated'
                           and r['k'] == 1))
    verdict_reasons.append(
        f'test k=1 lift 가 가장 큰 경계는 {best_thr}Å 이다. '
        f'경계마다 eligible 이 다르므로 공통 부분집합 표를 함께 읽어야 한다.')

    print('', flush=True)
    print('*** 결과 — 주 경계 '
          f'{PRIMARY_THRESHOLD}Å, test, 규칙 A ***', flush=True)
    print(f"{'점수원':>34s} {'k=1':>9s} {'k=3':>9s} {'k=5':>9s}", flush=True)
    for src in ('random', 'frozen_model|designated', 'frozen_model|seed_mean',
                f'B1|{PRIMARY_BASELINE}', f'B2|{secondary}'):
        vals = []
        for k in TOPK:
            v = pull('test', src, k)
            vals.append('     —   ' if v is None else f'{v:+9.4f}')
        print(f'{src:>34s} {vals[0]} {vals[1]} {vals[2]}', flush=True)
    print('  (무작위는 lift 0 기준선입니다)', flush=True)
    print('', flush=True)
    print('*** 짝지은 비교 ***', flush=True)
    for line in verdict_reasons:
        print(f'  {line}', flush=True)
    print('', flush=True)
    print('*** 경계별 여백 (test) ***', flush=True)
    print(f"{'경계':>6s} {'eligible':>9s} {'무작위 k5':>10s} {'여백':>8s} "
          f"{'모델 k1 lift':>12s} {'회수율 k1':>10s}", flush=True)
    for thr in THRESHOLDS:
        hr = next(r for r in headroom_rows
                  if r['threshold'] == thr and r['split'] == 'test')
        ml = next(r['lift'] for r in summary_rows
                  if r['threshold'] == thr and r['split'] == 'test'
                  and r['source'] == 'frozen_model|designated' and r['k'] == 1)
        rec = per_threshold[f'{thr:.1f}'].get('recovered_share_k1')
        print(f"{thr:6.1f} {hr['eligible_systems']:9d} {hr['random_k5']:10.4f} "
              f"{hr['headroom_k5']:8.4f} {ml:+12.4f} "
              f"{(rec if rec is not None else float('nan')):10.4f}", flush=True)
    print('', flush=True)
    print(f'판정 제안: {side}', flush=True)
    print(f'  {recommend}', flush=True)
    print('  최종 결정은 사람이 합니다.', flush=True)

    # ── 출력 ────────────────────────────────────────────────────────────────
    _io.save_csv(out / 'contrast_summary.csv', summary_rows,
                   ('threshold', 'split', 'source', 'role', 'k', 'rate', 'lift',
                    'lift_se', 'hits', 'systems'))
    _io.save_csv(out / 'paired_tests.csv', paired_rows,
                   ('threshold', 'k', 'comparison', 'model_hits', 'baseline_hits',
                    'baseline_only', 'model_only', 'n_discordant', 'diff_targets',
                    'diff_rate', 'diff_se', 'p_value', 'significant', 'systems'))
    _io.save_csv(out / 'headroom.csv', headroom_rows,
                   ('threshold', 'split', 'eligible_systems', 'random_k1',
                    'random_k3', 'random_k5', 'headroom_k5', 'headroom_targets_k5'))
    _io.save_csv(out / 'single_feature_contrast.csv', single_rows,
                   ('threshold', 'split', 'feature', 'sign', 'reading',
                    'in_final_7', 'lift_k1', 'lift_k3', 'lift_k5', 'lift_se_k1'))
    _io.save_csv(out / 'common_subset.csv', common_rows,
                   ('threshold', 'systems', 'k', 'random', 'model_rate',
                    'model_lift', 'B1_rate', 'B1_lift', 'model_minus_B1'))
    _io.save_csv(out / 'nan_sensitivity.csv', nan_rows,
                   ('policy', 'lift_k1', 'lift_k3', 'lift_k5'))
    _io.save_csv(out / 'monotonicity_check.csv', mono_rows,
                   ('feature', 'raw_rank_dev_lift_k1',
                    'trained_single_dev_lift_k1', 'gap_trained_minus_raw',
                    'likely_non_monotone', 'in_final_7'))

    # 입력이 실행 중에 바뀌지 않았는지 다시 봅니다(38번과 같은 장치).
    changed = []
    for source in sources:
        try:
            info = os.stat(source['path'])
            if (info.st_size, info.st_mtime_ns) != (source['size_bytes'],
                                                    source['mtime_ns']):
                changed.append(source['path'])
        except OSError:
            changed.append(source['path'])
    status = 'CONTRAST_COMPLETE' if not changed else 'CHECK_REQUIRED'

    report = {
        'version': VERSION, 'status': status, 'output_dir': str(out),
        'preregistration': list(PREREGISTRATION),
        'picks_nothing': True, 'trains_nothing': True,
        'question': ('굳힌 모델이 기존 점수 단독보다 나은가. '
                     '그리고 경계를 조이면 판별력이 보이는가.'),
        'primary_threshold': PRIMARY_THRESHOLD, 'thresholds': list(THRESHOLDS),
        'primary_baseline': PRIMARY_BASELINE,
        'secondary_baseline': secondary,
        'secondary_baseline_rule': SECONDARY_BASELINE_RULE,
        'direction_split': DIRECTION_SPLIT,
        'directions': directions,
        'dev_single_ladder_top20': [
            {'feature': f, 'dev_lift_k1': directions[f]['dev_lift_k1'],
             'reading': directions[f]['reading'],
             'in_final_7': f in final_features} for f in dev_ladder[:20]],
        'n_single_candidates': len(feats),
        'monotonicity_check': mono_rows[:20],
        'selection_dir': str(args.selection_dir),
        'per_threshold': per_threshold,
        'eligible_trace': eligible_trace,
        'nan_sensitivity': nan_rows,
        'matrix': str(args.matrix), 'freeze_dir': str(args.freeze_dir),
        'sources': sources, 'features': final_features,
        'model_sha256': model_sha, 'seed_models': [p.name for p in seed_paths],
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'support_sha256': {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [_t38_path]},
        'python': sys.executable, 'xgboost': xgboost.__version__,
        'selfcheck': checks,
        'verdict': {'side': side, 'reasons': verdict_reasons,
                    'recommendation': recommend,
                    'alpha': ALPHA, 'decided_by_human': True},
        'limitations': [
            'dev 의 굳힌 모델 점수는 in-sample 이므로 단독과 비교하지 않았다.',
            '경계를 조이면 eligible 집합이 달라진다. 경계 간 비교는 공통 '
            '부분집합 표로만 해야 한다.',
            '생성기 자체의 신뢰도 점수(af3 ranking_score, ipTM 등)가 행렬에 없어 '
            '대조군에 넣지 못했다. 실무에서 가장 중요한 기준선이므로 '
            '원본 평가 CSV 에 있는지 확인이 필요하다.',
            '참고용 단독 N개 중 최대값은 부풀려진다. 주 대조군 둘만 판정에 쓴다.',
            '단독 대조군은 feature 원시값으로 줄을 세운 것이다. 이상 범위가 있어서 '
            '단조가 아닌 feature(결합 길이 등)는 이 방식이 과소평가한다. '
            'monotonicity_check.csv 가 어느 feature 가 그런지 알려준다. '
            'B1 은 차이가 작아 공정한 대조군이다.'],
        'changed_sources': changed,
        'elapsed_seconds': time.perf_counter() - started,
        'notes': [
            '무작위는 너무 약한 기준선이다. 35·37·38번이 무작위만 썼기 때문에 '
            '"기존 점수 하나보다 나은가"를 test 에서 한 번도 묻지 않았다.',
            '경계가 2.0Å 일 때 무작위가 이미 k=5 에서 0.8985 를 맞힌다. 여백이 '
            '10.15%p 뿐이라 어떤 방법도 작은 숫자만 낸다. 경계를 조이면 여백이 '
            '늘지만 eligible 집합도 달라지므로 공통 부분집합 표로 읽어야 한다.',
            '등급 경계가 sc_rmsd < 1.0 을 최고 등급으로 주므로 이 모델은 1.0Å 을 '
            '학습했다. 그런데 1.0Å 에서 평가한 적이 없다.']}
    _io.write_json(out / 'contrast_report.json', report)
    _io.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': status,
        'output_dir': str(out), 'verdict_side': side,
        'primary_baseline': PRIMARY_BASELINE, 'secondary_baseline': secondary,
        'selfcheck_failed': failed, 'sources_unchanged': not changed,
        'elapsed_seconds': round(time.perf_counter() - started, 2)})
    print('', flush=True)
    print(f'RUN_COMPLETE — {time.perf_counter() - started:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='굳힌 모델을 기존 점수 단독과 짝지어 비교하고, 경계를 조여 다시 잰다.')
    parser.add_argument('--matrix', type=Path, default=DEFAULT_MATRIX,
                        help='26번 통합 행렬 폴더')
    parser.add_argument('--freeze-dir', type=Path, default=DEFAULT_FREEZE,
                        help='37번이 굳힌 모델 폴더')
    parser.add_argument('--tag', type=str, default='',
                        help='출력 폴더 접미사. 기존 결과를 덮어쓰지 않습니다.')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261102)
    parser.add_argument('--shuffles', type=int, default=5)
    parser.add_argument('--relevance-bins', type=str, default='asym',
                        help='등급 경계 집합 이름. 참고용이며 평가는 이진입니다.')
    # 주의: 굳은 대조 결과(out/contrast/39_run_contrast_first)는 당시의
    # 32_run_selection_locked_rep5 로 돌았다(지금은 out/_archive/feature_selection/ 에 보관).
    # 아래 기본값은 현역 선별이다.
    parser.add_argument('--selection-dir', type=Path,
                        default=BASE / 'models'
                        / '32_run_selection_v44_rep5',
                        help='32번 결과 폴더. single_feature.csv 로 단조성을 봅니다.')
    parser.add_argument('--reuse-test', action='store_true',
                        help='test 를 다시 여는 것을 사람이 명시합니다. 필수입니다.')
    parser.add_argument('--skip-local-check', action='store_true',
                        help='로컬 예비 계산값과의 대조를 건너뜁니다(권장하지 않음).')
    args = parser.parse_args()
    args.matrix = args.matrix.absolute()
    args.freeze_dir = args.freeze_dir.absolute()
    args.selection_dir = args.selection_dir.absolute()
    run(args)


if __name__ == '__main__':
    main()
