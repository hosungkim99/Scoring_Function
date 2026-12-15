#!/usr/bin/env python3
"""재선별(45). 44번 후보 67개 중 **도움이 되는 것**을 고친 규칙으로 고릅니다.

**왜 다시 하는가** (2026-11-10, 33·34·35번 사후 분석)

    이전 선별(32~34번)은 네 군데가 틀렸습니다.
      ① 시스템 내 상수 feature 15개가 조합 후보에 들어가 "리간드 유형 × 접촉 수" 암기 규칙을 찾았다
      ② 탐색 1,294회의 최대값 부풀림(σ·√(2 ln N) ≈ 0.017)을 계산하지 않아 +0.007 증분을 믿었다
      ③ 교체 판정을 anchor 대비 증분이 아니라 top10 대비 총점으로 해 1.27σ 를 2σ 통과로 읽었다
      ④ anchor 문턱이 "> 0" 이라 잡음(+0.0015)이 셋 들어왔다
    그 결과 7-feature 모델이 test 에서 affinity 단독과 구분되지 않았습니다(39번).

**고친 규칙** (사전 등록. 실행 후 바꾸지 않음)

    행렬      44번 (상수 15개는 처음부터 후보에 없음)                  <- ① 교정
    학습기    40번이 고른 xgb_small_mono. 외우지 않는 바탕에서 재야 증분이 feature 의 값어치다
    기준선    B1 = affinity_score_only 원시값 줄세우기 (dev +0.0331)

    1단계 단독   후보 f 마다 [affinity, f] 로 학습해 B1 대비 증분. "f 혼자"가 아니다 —
                 비단조 feature 도 공정하게 재기 위해서(32번의 단독은 f 혼자 학습이었다).
                 통과 = 증분 >= SINGLE_SIGMA × SE (SE = 시스템 단위 짝지은 표준오차)   <- ④ 교정
                 통과한 것 = anchor
    2단계 부풀림  단계마다 비교 후보 수 N 으로 σ·√(2 ln N) 을 먼저 계산한다            <- ② 교정
    3단계 전진   출발 집합에서 매 라운드 "가장 크게 보태는 하나"를 더한다.
                 조건: 현 집합 대비 증분 >= max(ROUND_SIGMA × SE, 부풀림)              <- ③ 교정
                 못 넘으면 멈춘다.

    선생님 틀로: 1단계 통과 = 단독 feature, 3단계 추가 = 조합으로 유의미해진 feature.

    판정 지표   dev OOF 5폴드(클러스터) × 시드 5, 규칙 A, k=1, 2.0Å.  k=3·5·1.0Å 은 보고.
    test        열지 않는다. 최종 집합은 동결 단계가 굳히고 test 는 따로 한 번만 연다.

**second 에서 더한 것** (2026-11-11, first 결과의 사후 분석. 규칙은 실행 전에 적어 둔다)

    first 는 anchor = "단독 통과 전부의 합집합" 에서 출발했는데, 합집합(9개 +0.0616)이 최고
    단독 하나(+0.0737)보다 낮았다. 서로 겹치는 consensus feature 를 한꺼번에 넣어서 생긴
    공선성이다. 또 k=5 가 B1 보다 낮아졌는데(+0.0026), consensus 가 Top-5 를 한 덩어리로
    몰아넣기 때문이다. 그래서 세 가지를 더한다.

    --start empty      3단계 출발 집합을 [affinity] 로 둔다. 라운드 1 은 1단계 결과를 그대로
                       쓰므로(같은 학습) 추가 비용이 없다. 매 라운드의 집합이 모두 후보이며
                       trajectory 에 남는다. first 의 출발(anchor 합집합)은 --start anchor.
    --pair-pool N      전진 선택이 멈춘 뒤, 최종 집합 밖의 후보 중 단독 증분 상위 N 개로
                       쌍 (f, g) 을 전수 학습한다 [affinity, f, g]. 비교 기준은 둘 중 나은
                       단독 [affinity, f] / [affinity, g]. 통과 = 증분 >= max(2σ, 쌍 수로 부풀림).
                       통과한 쌍 중 최고를 최종 집합에 얹어 같은 문턱을 넘으면 채택한다.
                       "둘 이상 묶어야만 유의미한 조합" 을 부풀림을 빼고 찾는 유일한 자리다.
    다양성 규칙 평가   41번의 pose 쌍 RMSD 로 "이미 고른 pose 와 D Å 안이면 건너뛴다" 를
                       Top-k 선택에 얹어 k=3·5 성공률을 다시 잰다(학습 없음, 선택만 바뀜).
                       B1·F3·trajectory 의 모든 집합에 대해 plain / ruleA × D ∈ DIVERSITY_RMSD.
                       판정 눈금은 D = 2.0 (성공 정의와 같은 값). 이것은 feature 선별이
                       아니라 **선택 규칙** 이므로 최종 집합을 바꾸지 않고 보고만 한다.

**평가 전용 모드 (--evaluate-only. 2026-11-19)**

    선별을 하지 않고 **이름 붙인 집합들을 같은 눈금으로 재기만** 합니다. 규칙은 건드리지
    않으므로 사전 등록을 깨지 않습니다. A(32~34 합집합)와 B(45 최종)를 같은 학습기·같은
    dev OOF·같은 Top-k 정의로 나란히 놓기 위한 자리입니다.

    --set NAME=f1,f2      이름과 feature 를 직접 준다(여러 번 가능)
    --union-run DIR       34번 폴더의 final_feature_set.json 에서 A 집합을 읽는다
    --reselect-run DIR    45번 폴더의 final_feature_set.json 에서 B 집합을 읽는다

    **카탈로그 밖 열도 읽습니다.** A 의 ligand_sasa_complex_A2 처럼 44 가 후보에서 뺀 열이
    집합에 있을 수 있습니다. 제외는 "후보에서 뺀다" 이지 "행렬에서 지운다" 가 아니므로
    그대로 평가할 수 있고, 그 사실을 보고서에 적습니다.

    **다양성은 두 방향으로 잽니다.**
      ① 집합 안에서  표준 선택 -> 다양성 선택의 증분 (기존 diversity.csv 와 같은 값)
      ② 집합 사이    각 집합의 **다양성 선택 결과**를 B1 의 다양성 선택과 짝지어 비교
    ②가 지금까지 없던 숫자입니다. "최종+다양성(0.0250)이 B1+다양성(0.0182)보다 나은가" 는
    ①로는 답할 수 없습니다.

출력: out/models/45_run_reselect[_TAG]/
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import importlib.util
import json
import math
import os
from itertools import combinations
from pathlib import Path
import time

# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
# 등록표가 없는 단독 사본에서는 같은 폴더의 40번을 직접 찾습니다(대비책).
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is not None:
    _paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
    _paths = importlib.util.module_from_spec(_paths_spec)
    _paths_spec.loader.exec_module(_paths)
    _l40_path = _paths.locate('40_learner_ladder.py')
else:
    _l40_path = Path(__file__).resolve().with_name('40_learner_ladder.py')
    if not _l40_path.is_file():
        raise RuntimeError('common/paths.py 도, 같은 폴더의 40_learner_ladder.py 도 없습니다.')
_spec = importlib.util.spec_from_file_location('ladder_support', _l40_path)
ladder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ladder)
contrast = ladder.contrast

# 공통 모듈과 src 모듈에서 바로 가져옵니다. 예전에는 40번을 통째로 불러
# 그 안을 거쳐 봤고, 그래서 28번까지 사슬이 이어졌습니다.
_evaluate = _paths.load_common('evaluate')
_io = _paths.load_common('io')
_matrix = _paths.load_src('matrix')
_rules = _paths.load_src('rules')

VERSION = 'reselect_0.4.1'
# 모델을 학습·선별하는 단계의 산출물은 전부 out/models/<러너이름[_태그]>/ 아래로 모읍니다.
# (설정 하나 = 폴더 하나 규약. 예전에는 작업 종류마다 폴더가 따로였습니다 — 'reselect')
OUT_KIND = 'models'
OUT_BASE = '45_run_reselect'
KEYS = _matrix.KEYS
BASE = _matrix.BASE
HEADLINE_RULE = _evaluate.HEADLINE_RULE
TOPK = (1, 3, 5)
DEFAULT_MATRIX = BASE / 'feature_matrix_all' / '44_run_integrate_v2_v2'
DEFAULT_CONSENSUS_DIR = BASE / 'consensus' / '41_run_consensus_full'

# ── 사전 등록 상수 ─────────────────────────────────────────────────────────
PRIMARY_THRESHOLD = 2.0
THRESHOLDS = (2.0, 1.0)
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)
PRIMARY_BASELINE = 'affinity_score_only'
LEARNER = 'xgb_small_mono'        # 40번 second 의 제안 (칸 12)
SINGLE_SIGMA = 2.0                # 1단계: 증분 >= 2 × SE
ROUND_SIGMA = 2.0                 # 3단계: 증분 >= max(2 × SE, 부풀림)
PAIR_SIGMA = 2.0                  # 쌍 탐색: 증분 >= max(2 × SE, 부풀림)
MAX_ROUNDS = 10
F3_REFERENCE = ('affinity_score_only', 'cnn_score_score_only', 'cnn_affinity_score_only')
REFERENCE_40 = {'B1_lift_k1': 0.0331, 'F3_small_mono_lift_k1': 0.0400}   # 40번 second 값
REFERENCE_TOL = 0.006
# 다양성 규칙: 이미 고른 pose 와 리간드 RMSD 가 D Å 미만이면 건너뜁니다. 판정 눈금은 2.0.
DIVERSITY_RMSD = (1.0, 2.0, 3.0)
DIVERSITY_PRIMARY = 2.0
DIVERSITY_RULES = ('plain', 'ruleA')
# 44번이 걸러냈어야 하는 시스템 내 상수 15개. 후보에 하나라도 있으면 행렬이 잘못된 것입니다.
EXPECTED_CONSTANTS = ('lig_mol_weight', 'lig_heavy_atoms', 'lig_rotatable_bonds', 'lig_hbd',
                      'lig_hba', 'lig_tpsa', 'lig_logp', 'lig_ring_count', 'lig_aromatic_rings',
                      'lig_fraction_csp3', 'lig_num_heteroatoms', 'lig_formal_charge',
                      'lig_bond_count', 'metal_in_ligand_count', 'metal_observed_count')

PREREGISTRATION = (
    '이 실행은 test 를 열지 않는다. dev OOF 로만 잰다.',
    f'학습기 {LEARNER} 고정(40번). 단조 제약은 gnina 셋에만.',
    f'단독 = [affinity, f] 로 학습해 B1 대비 증분. 통과 = 증분 >= {SINGLE_SIGMA}×SE(짝지은).',
    '부풀림 = 단계의 비교 후보 수 N 으로 중앙 SE × sqrt(2 ln N). 탐색 전에 계산한다.',
    f'전진 선택: 현 집합 대비 증분 >= max({ROUND_SIGMA}×SE, 부풀림) 인 최고 하나씩. '
    f'기본 최대 {MAX_ROUNDS} 라운드(--max-rounds 로 바꾼다).',
    '--exclude f1,f2: 그 이름들을 후보에서 뺀다. 1단계·전진·쌍 탐색 모두에서 빠진다. '
    '기준선 affinity_score_only 는 뺄 수 없다.',
    '--force-rounds N: 문턱을 못 넘어 중단된 뒤에도 N 라운드를 더 돌아 **기록만** 남긴다. '
    '최종 집합은 문턱을 지킨 시점으로 되돌린다 — 판정을 바꾸지 않는다.',
    '--set 등 이름 붙인 집합의 feature 순서는 사전순으로 고정한다. colsample_bytree=0.8 이 '
    '열 번호로 뽑으므로 순서가 다르면 같은 집합도 다른 숫자가 나온다.',
    '--start empty: 출발 집합 [affinity]. --start anchor: 단독 통과 전부의 합집합(first).',
    f'--pair-pool N: 최종 집합 밖 단독 상위 N 개의 모든 쌍을 학습. 기준 = 둘 중 나은 단독. '
    f'통과 = 증분 >= max({PAIR_SIGMA}×SE, 쌍 수 부풀림). 통과 최고 쌍을 최종에 얹어 같은 문턱을 '
    f'넘으면 채택.',
    f'다양성 규칙은 보고만 한다(최종 집합을 바꾸지 않음). 판정 눈금 D={DIVERSITY_PRIMARY}Å, '
    f'k=5, ruleA.',
    'k=5 는 문턱이 아니라 보고다. 최종 집합의 k=5 가 B1 보다 낮으면 판정에 적는다.',
    'B1 과 F3×small_mono 는 40번 값을 재현해야 한다(허용 0.006).',
    '판정은 제안이며 최종 결정은 사람이 한다.')


# ── 측정 ────────────────────────────────────────────────────────────────────
def train_scores(feature_names, dev, threads):
    """feature 집합 하나를 시드마다 OOF 학습해 점수 벡터 목록을 돌려줍니다."""
    import numpy as np
    spec = ladder.LEARNERS[LEARNER]
    X = dev['frame'][list(feature_names)].to_numpy(dtype=np.float32, na_value=np.nan)
    scores = []
    for seed in SEEDS:
        score, _ = ladder.oof_scores(spec, list(feature_names), X, dev['rel'], dev['nn'],
                                     dev['codes'], dev['fold_of'], dev['known'], dev['folds'],
                                     threads, seed)
        scores.append(score)
    return scores


def hits_from_scores(scores, groups_by_thr):
    """시드별 점수 → (경계,k)별 시스템 단위 평균 적중(0~1). 짝지은 비교는 이 벡터끼리 뺍니다."""
    import numpy as np
    acc = {}
    for score in scores:
        for thr, groups in groups_by_thr.items():
            hits = contrast.hit_vectors(groups, score)
            for k in TOPK:
                v = hits[(HEADLINE_RULE, k)].astype(np.float64)
                acc[(thr, k)] = acc.get((thr, k), 0.0) + v / len(scores)
    return acc


def train_hits(feature_names, dev, groups_by_thr, threads):
    """first 와 같은 결과: 적중 벡터만 필요할 때(점수는 버림)."""
    return hits_from_scores(train_scores(feature_names, dev, threads), groups_by_thr)


def paired(a, b):
    """시스템 단위 적중 벡터 a − b 의 평균과 표준오차."""
    import numpy as np
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = d.size
    return float(d.mean()), (float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else None)


def lift_of(hits, rand):
    import numpy as np
    return float((np.asarray(hits) - rand).mean())


def inflation(se_values, n_candidates):
    """후보 N개 중 최대값의 부풀림. 36·39번과 같은 식, SE 는 중앙값."""
    import numpy as np
    vals = [s for s in se_values if s is not None]
    if not vals or n_candidates < 2:
        return 0.0
    return float(np.median(vals)) * math.sqrt(2.0 * math.log(n_candidates))


# ── 다양성 규칙 (선택만 바뀜, 학습 없음) ────────────────────────────────────
def load_pairwise(consensus_dir, devf):
    """41번의 pose 쌍 리간드 RMSD 를 dev 시스템별 행렬로 읽습니다.

    pairwise_rmsd.parquet 의 i·j 는 41번이 (model, seed, sample) 순으로 매긴 pose_index 이고,
    consensus_features.parquet 가 pose 키마다 그 번호를 들고 있습니다. 행렬 행 순서를 믿지
    않고 키로 맞춥니다. 없는 pose(41번이 건너뜀)는 번호가 없어 "거리 모름" 으로 둡니다.
    """
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    feat_path = Path(consensus_dir) / 'consensus_features.parquet'
    pair_path = Path(consensus_dir) / 'pairwise_rmsd.parquet'
    if not (feat_path.exists() and pair_path.exists()):
        return None, {'available': False, 'reason': f'41번 결과가 없습니다: {consensus_dir}'}
    cf = pd.read_parquet(feat_path, columns=KEYS + ['pose_index'])
    cf['system_id'] = cf['system_id'].astype(str)
    cf['model'] = cf['model'].astype(str)
    for k in ('seed', 'sample'):
        cf[k] = cf[k].astype(int)
    key = devf[KEYS].copy()
    key['system_id'] = key['system_id'].astype(str)
    key['model'] = key['model'].astype(str)
    for k in ('seed', 'sample'):
        key[k] = key[k].astype(int)
    key['_row'] = np.arange(len(key))
    merged = key.merge(cf, on=KEYS, how='left').sort_values('_row')
    pose_index = merged['pose_index'].to_numpy(dtype=np.float64, na_value=np.nan)
    dev_systems = set(devf['system_id'].astype(str).unique())
    sizes = {}
    for sid, n in devf.groupby('system_id', sort=False).size().items():
        sizes[str(sid)] = int(n)
    mats = {}
    n_pairs = 0
    pf = pq.ParquetFile(pair_path)
    for batch in pf.iter_batches(batch_size=1_000_000, columns=['system_id', 'i', 'j', 'lig_rmsd']):
        tab = batch.to_pandas()
        tab['system_id'] = tab['system_id'].astype(str)
        tab = tab[tab['system_id'].isin(dev_systems)]
        if tab.empty:
            continue
        for sid, sub in tab.groupby('system_id', sort=False):
            m = mats.get(sid)
            if m is None:
                dim = int(max(sizes.get(sid, 0), int(sub['i'].max()) + 1, int(sub['j'].max()) + 1))
                m = np.full((dim, dim), np.nan, dtype=np.float32)
                mats[sid] = m
            i = sub['i'].to_numpy(dtype=np.int64)
            j = sub['j'].to_numpy(dtype=np.int64)
            v = sub['lig_rmsd'].to_numpy(dtype=np.float32)
            if i.max() >= m.shape[0] or j.max() >= m.shape[0]:
                dim = int(max(i.max(), j.max()) + 1)
                bigger = np.full((dim, dim), np.nan, dtype=np.float32)
                bigger[:m.shape[0], :m.shape[1]] = m
                m = bigger
                mats[sid] = m
            m[i, j] = v
            m[j, i] = v
            n_pairs += int(len(sub))
    info = {'available': True, 'consensus_dir': str(consensus_dir),
            'dev_systems_with_matrix': len(mats), 'dev_systems': len(dev_systems),
            'dev_poses_with_index': int(np.isfinite(pose_index).sum()), 'dev_poses': int(len(devf)),
            'pairs_loaded': n_pairs}
    return {'pose_index': pose_index, 'mats': mats}, info


def full_rule_order(gens_sorted, mode):
    """rule_order 와 같은 규칙이되 kmax 로 자르지 않은 전체 순열. 건너뛴 자리를 뒤에서 채우기 위함."""
    n = len(gens_sorted)
    if mode == 'plain':
        return list(range(n))
    seen, first, rest = set(), [], []
    for i, gen in enumerate(gens_sorted):
        if gen in seen:
            rest.append(i)
        else:
            seen.add(gen)
            first.append(i)
    return first + rest


def diverse_pick(order_local, mat, pidx_local, dmin, kmax):
    """점수순 후보(시스템 내 위치)를 앞에서부터 보며, 이미 고른 것과 dmin 미만이면 건너뜁니다.

    거리를 모르면(행렬 없음·번호 없음·NaN) 건너뛰지 않습니다. kmax 를 못 채우면 건너뛴 것을
    원래 순서대로 다시 넣습니다(성공 정의가 "k 개 중 하나" 라 빈자리를 두지 않습니다).
    """
    import numpy as np
    picked, skipped = [], []
    for pos in order_local:
        if len(picked) == kmax:
            break
        ok = True
        if mat is not None:
            a = pidx_local[pos]
            if np.isfinite(a):
                ai = int(a)
                for q in picked:
                    b = pidx_local[q]
                    if np.isfinite(b):
                        d = mat[ai, int(b)]
                        if np.isfinite(d) and d < dmin:
                            ok = False
                            break
        (picked if ok else skipped).append(pos)
    if len(picked) < kmax:
        picked += skipped[:kmax - len(picked)]
    return picked


def diverse_hit_vectors(groups, score, pairwise, rule, dmin, ks):
    """다양성 규칙을 얹은 k 별 시스템 단위 성공(bool)."""
    import numpy as np
    kmax = max(ks)
    out = {k: np.zeros(len(groups), dtype=bool) for k in ks}
    for gi, g in enumerate(groups):
        s, n = g['start'], g['size']
        chunk = score[s:s + n]
        chunk = np.where(np.isnan(chunk), -np.inf, chunk)
        order = np.lexsort((g['tie'], -chunk))                 # 점수 내림차순(동점은 tie)
        perm = full_rule_order(g['gen'][order], rule)          # 규칙 적용 후 전체 순열
        order_local = [int(order[i]) for i in perm]
        mat = pairwise['mats'].get(str(g['system_id'])) if pairwise else None
        pidx_local = pairwise['pose_index'][s:s + n] if pairwise else None
        picked = diverse_pick(order_local, mat, pidx_local, dmin, kmax)
        for k in ks:
            out[k][gi] = bool(g['nn'][picked[:k]].any())
    return out


def diversity_table(label, scores, groups, rand, pairwise):
    """한 집합(시드별 점수)에 대해 규칙 × D × k 의 표준 선택 대비 증분을 냅니다."""
    import numpy as np
    ks = (3, 5)
    rows = []
    base = {}
    for rule in DIVERSITY_RULES:
        for k in ks:
            base[(rule, k)] = 0.0
    for score in scores:
        hv = contrast.hit_vectors(groups, score)
        for rule in DIVERSITY_RULES:
            for k in ks:
                base[(rule, k)] = base[(rule, k)] + hv[(rule, k)].astype(np.float64) / len(scores)
    for rule in DIVERSITY_RULES:
        for dmin in DIVERSITY_RMSD:
            acc = {k: 0.0 for k in ks}
            for score in scores:
                hv = diverse_hit_vectors(groups, score, pairwise, rule, dmin, ks)
                for k in ks:
                    acc[k] = acc[k] + hv[k].astype(np.float64) / len(scores)
            for k in ks:
                inc, se = paired(acc[k], base[(rule, k)])
                rows.append({'set': label, 'rule': rule, 'rmsd_min': dmin, 'k': k,
                             'lift_standard': round(lift_of(base[(rule, k)], rand[k]), 4),
                             'lift_diverse': round(lift_of(acc[k], rand[k]), 4),
                             'inc': round(inc, 4), 'se': (round(se, 5) if se is not None else None),
                             'sigma_ratio': (round(inc / se, 2) if se else None)})
    return rows


def diversity_vectors(scores, groups, pairwise, ks=(3, 5)):
    """표준 선택과 다양성 선택의 시스템 단위 성공 벡터를 한 번만 계산해 돌려줍니다.

    diversity_table 과 같은 계산이지만, 집합 **사이** 비교를 하려면 벡터 자체가 필요합니다.
    두 번 돌리지 않으려고 따로 뺐습니다.
    """
    import numpy as np
    base, accs = {}, {}
    for rule in DIVERSITY_RULES:
        for k in ks:
            base[(rule, k)] = 0.0
    for score in scores:
        hv = contrast.hit_vectors(groups, score)
        for rule in DIVERSITY_RULES:
            for k in ks:
                base[(rule, k)] = base[(rule, k)] + hv[(rule, k)].astype(np.float64) / len(scores)
    for rule in DIVERSITY_RULES:
        for dmin in DIVERSITY_RMSD:
            acc = {k: 0.0 for k in ks}
            for score in scores:
                hv = diverse_hit_vectors(groups, score, pairwise, rule, dmin, ks)
                for k in ks:
                    acc[k] = acc[k] + hv[k].astype(np.float64) / len(scores)
            for k in ks:
                accs[(rule, dmin, k)] = acc[k]
    return base, accs


def load_named_set(path, name):
    """34번·45번 폴더의 final_feature_set.json 에서 feature 목록을 읽습니다(둘 다 'features' 키)."""
    p = Path(path) / 'final_feature_set.json'
    if not p.is_file():
        raise FileNotFoundError(f'{name}: {p} 가 없습니다.')
    d = json.loads(p.read_text(encoding='utf-8'))
    feats = d.get('features')
    if not feats:
        raise ValueError(f'{name}: {p} 에 features 가 없습니다.')
    label = d.get('label')
    return (f'{name}:{label}' if label else name), list(feats)


def resolve_eval_sets(args):
    """--union-run / --reselect-run / --set 에서 (이름, feature 목록) 을 모읍니다."""
    sets = []
    if args.union_run:
        sets.append(load_named_set(args.union_run, 'A'))
    if args.reselect_run:
        sets.append(load_named_set(args.reselect_run, 'B'))
    for spec in (args.set or []):
        name, sep, rest = spec.partition('=')
        if not sep or not rest.strip():
            raise ValueError(f'--set 형식이 NAME=f1,f2 가 아닙니다: {spec}')
        feats = [f.strip() for f in rest.split(',') if f.strip()]
        sets.append((name.strip(), feats))
    if not sets:
        raise ValueError('--evaluate-only 인데 평가할 집합이 없습니다 '
                         '(--set / --union-run / --reselect-run 중 하나는 주세요).')
    # 순서를 사전순으로 고정합니다. colsample_bytree=0.8 이 열 **번호**로 뽑으므로
    # 같은 집합이라도 순서가 다르면 다른 나무가 자라 숫자가 흔들립니다(0.4.1).
    canon = []
    for name, feats in sets:
        ordered = sorted(dict.fromkeys(feats))
        if ordered != list(feats):
            print(f'  [순서 표준화] {name}: 받은 순서를 사전순으로 고칩니다.', flush=True)
        canon.append((name, ordered))
    return canon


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
    print(f'  이번 실행: --start {args.start} | --pair-pool {args.pair_pool} | '
          f'다양성 {"평가" if not args.no_diversity else "생략"}', flush=True)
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
    print('xgboost', xgboost.__version__, '| 행렬', args.matrix.name, flush=True)

    catalog = pd.read_csv(catalog_path).set_index('feature')
    meta_cols = ['system_id', 'model', 'seed', 'sample', 'pose_id', 'sc_rmsd',
                 'near_native', 'label_known', 'split', 'cv_fold']
    eval_sets = resolve_eval_sets(args) if args.evaluate_only else []
    # 44 가 후보에서 뺀 열이 평가 집합에 있을 수 있습니다(제외 = 카탈로그에서 뺌, 행렬에는 남음).
    extra_cols = sorted({f for _, fs in eval_sets for f in fs} - set(catalog.index))
    if extra_cols:
        print(f'평가 전용: 카탈로그 밖 열 {len(extra_cols)}개를 함께 읽습니다 — {extra_cols}', flush=True)
    frame = pd.read_parquet(matrix_path,
                            columns=meta_cols + catalog.index.tolist() + extra_cols)
    frame['near_native'] = frame['near_native'].fillna(False).astype(bool)
    frame['label_known'] = frame['label_known'].fillna(False).astype(bool)
    frame = frame.sort_values(KEYS, kind='mergesort').reset_index(drop=True)
    frame['_tie'] = frame['pose_id'].map(_evaluate.tie_key)
    feats, dropped = _matrix.select_features(frame, catalog, set())
    if PRIMARY_BASELINE not in feats:
        raise ValueError(f'{PRIMARY_BASELINE} 이 후보에 없습니다.')
    candidates = [f for f in feats if f != PRIMARY_BASELINE]
    excluded = [s.strip() for s in args.exclude.split(',') if s.strip()]
    if excluded:
        if PRIMARY_BASELINE in excluded:
            raise ValueError(f'{PRIMARY_BASELINE} 은 기준선이라 --exclude 로 뺄 수 없습니다.')
        known, full_csv = set(frame.columns) | set(catalog.index), args.matrix / 'feature_catalog_full.csv'
        if full_csv.is_file():
            import csv as _csv
            with open(full_csv, newline='', encoding='utf-8-sig') as _h:
                known |= {r[0].strip() for r in list(_csv.reader(_h))[1:] if r and r[0].strip()}
        unknown = [f for f in excluded if f not in known]
        if unknown and full_csv.is_file():
            raise ValueError(f'--exclude 에 44 가 모르는 이름이 있습니다(오타?): {unknown}')
        if unknown:
            print(f'  주의: {full_csv.name} 이 없어 이름을 검증하지 못했습니다: {unknown}', flush=True)
        already = [f for f in excluded if f not in candidates]
        hit = [f for f in excluded if f in candidates]
        candidates = [f for f in candidates if f not in excluded]
        print(f'--exclude {len(hit)}개를 후보에서 뺐습니다: {hit}', flush=True)
        if already:
            print(f'  (이미 후보가 아니었음 — 44 가 가드로 뺐거나 행렬에 없는 열) {already}', flush=True)
    if args.max_candidates:
        candidates = candidates[:args.max_candidates]      # 연기 시험·빠른 점검용
    if args.quick:
        global SEEDS
        SEEDS = SEEDS[:1]
    print(f'후보 {len(feats)}개 (카탈로그 {len(catalog)}, select_features 탈락 {len(dropped)}) '
          f'| affinity 제외 비교 대상 {len(candidates)}개 | 시드 {len(SEEDS)}', flush=True)

    devf = frame[frame['split'] == 'dev'].reset_index(drop=True)
    codes = pd.factorize(devf['system_id'], sort=False)[0]
    if not np.all(np.diff(codes) >= 0):
        raise ValueError('dev 시스템 그룹이 연속이 아닙니다.')
    fold_of = devf['cv_fold'].astype(int).to_numpy()
    folds = sorted(int(f) for f in np.unique(fold_of))
    known = devf['label_known'].to_numpy(dtype=bool)
    sc = devf['sc_rmsd'].to_numpy(dtype=np.float64, na_value=np.nan)
    rel = _rules.relevance_from_sc(sc, _rules.BIN_SETS['asymmetric'], 'graded')
    nn2 = known & np.isfinite(sc) & (sc < PRIMARY_THRESHOLD)
    dev = {'frame': devf, 'codes': codes, 'fold_of': fold_of, 'folds': folds,
           'known': known, 'rel': rel, 'nn': nn2}
    groups_by_thr = {thr: contrast.build_groups(devf, codes, thr)[0] for thr in THRESHOLDS}
    rand = {(thr, k): contrast.random_vector(groups_by_thr[thr], k)
            for thr in THRESHOLDS for k in TOPK}
    n_sys = {thr: len(groups_by_thr[thr]) for thr in THRESHOLDS}
    print(f'DEV: poses {len(devf)} | eligible ' +
          ' / '.join(f'{thr}Å {n}' for thr, n in n_sys.items()) + f' | 폴드 {folds}', flush=True)

    # ── 기준선 B1 (학습 없음) ────────────────────────────────────────────────
    vals = {PRIMARY_BASELINE: devf[PRIMARY_BASELINE].to_numpy(dtype=np.float64, na_value=np.nan)}
    direction, _ = contrast.pick_direction(devf, codes, vals, [PRIMARY_BASELINE], PRIMARY_THRESHOLD)
    b1_score = direction[PRIMARY_BASELINE]['sign'] * vals[PRIMARY_BASELINE]
    b1 = {}
    for thr, groups in groups_by_thr.items():
        hits = contrast.hit_vectors(groups, b1_score)
        for k in TOPK:
            b1[(thr, k)] = hits[(HEADLINE_RULE, k)].astype(np.float64)
    P = (PRIMARY_THRESHOLD, 1)
    b1_lift = lift_of(b1[P], rand[P])
    print(f"B1 {PRIMARY_BASELINE} ({direction[PRIMARY_BASELINE]['reading']}) "
          f"k=1 lift {b1_lift:+.4f} | k=5 {lift_of(b1[(PRIMARY_THRESHOLD, 5)], rand[(PRIMARY_THRESHOLD, 5)]):+.4f}",
          flush=True)

    # ── 참조: F3 × small_mono (40번 칸 12 재현) ───────────────────────────────
    t0 = time.perf_counter()
    f3_scores = train_scores(F3_REFERENCE, dev, args.threads)
    f3_hits = hits_from_scores(f3_scores, groups_by_thr)
    f3_lift = lift_of(f3_hits[P], rand[P])
    print(f'F3×{LEARNER} k=1 lift {f3_lift:+.4f} (40번 {REFERENCE_40["F3_small_mono_lift_k1"]:+.4f}) '
          f'[{time.perf_counter() - t0:.0f}s]', flush=True)

    def summarize(hits_acc, base_hits, label):
        """(경계,k) 전부에 대해 lift 와 base 대비 짝지은 증분·SE."""
        row = {'set': label}
        for thr in THRESHOLDS:
            for k in TOPK:
                key = (thr, k)
                row[f'lift|{thr}|k{k}'] = round(lift_of(hits_acc[key], rand[key]), 4)
                inc, se = paired(hits_acc[key], base_hits[key])
                row[f'inc|{thr}|k{k}'] = round(inc, 4)
                row[f'se|{thr}|k{k}'] = (round(se, 5) if se is not None else None)
        return row

    # ── 평가 전용 모드 (선별하지 않음. 보고만) ──────────────────────────────
    if args.evaluate_only:
        print('', flush=True)
        print('*** 평가 전용 — 이름 붙인 집합을 같은 눈금으로 ***', flush=True)
        groups = groups_by_thr[PRIMARY_THRESHOLD]
        rand_k = {k: rand[(PRIMARY_THRESHOLD, k)] for k in TOPK}
        pairwise, dinfo = load_pairwise(args.consensus_dir, devf)
        if pairwise is None:
            print(f"  다양성 생략: {dinfo['reason']}", flush=True)
        named = [('B1', [PRIMARY_BASELINE]), ('F3', list(F3_REFERENCE))] + eval_sets
        set_rows, div_rows, accs_by_set = [], [], {}
        for label, fs in named:
            miss = [f for f in fs if f not in frame.columns]
            if miss:
                raise ValueError(f'{label}: 행렬에 없는 열 {miss}')
            t0 = time.perf_counter()
            if list(fs) == [PRIMARY_BASELINE]:
                scores, hits = [b1_score], b1            # 학습 없음
            else:
                scores = train_scores(fs, dev, args.threads)
                hits = hits_from_scores(scores, groups_by_thr)
            row = summarize(hits, b1, label)
            row['n_features'] = len(fs)
            row['outside_catalog'] = ' '.join(f for f in fs if f not in catalog.index)
            row['features'] = ' '.join(fs)
            set_rows.append(row)
            print(f"  {label:20s} n={len(fs):<2} lift k1 {row['lift|2.0|k1']:+.4f} "
                  f"k3 {row['lift|2.0|k3']:+.4f} k5 {row['lift|2.0|k5']:+.4f} | "
                  f"B1 대비 k1 {row['inc|2.0|k1']:+.4f} (SE {row['se|2.0|k1']}) "
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)
            if pairwise is not None:
                base, accs = diversity_vectors(scores, groups, pairwise)
                accs_by_set[label] = accs
                for (rule, dmin, k), vec in accs.items():
                    inc, se = paired(vec, base[(rule, k)])
                    div_rows.append({'set': label, 'rule': rule, 'rmsd_min': dmin, 'k': k,
                                     'lift_standard': round(lift_of(base[(rule, k)], rand_k[k]), 4),
                                     'lift_diverse': round(lift_of(vec, rand_k[k]), 4),
                                     'inc_vs_standard': round(inc, 4),
                                     'se_vs_standard': (round(se, 5) if se is not None else None),
                                     'sigma_vs_standard': (round(inc / se, 2) if se else None)})
        # 집합 **사이** 비교 — 각 집합의 다양성 결과를 B1 의 다양성 결과와 짝지어 뺀다.
        cross_rows = []
        if 'B1' in accs_by_set:
            ref = accs_by_set['B1']
            for label, accs in accs_by_set.items():
                for key, vec in accs.items():
                    rule, dmin, k = key
                    inc, se = paired(vec, ref[key])
                    cross_rows.append({'set': label, 'vs': 'B1', 'rule': rule, 'rmsd_min': dmin,
                                       'k': k, 'inc': round(inc, 4),
                                       'se': (round(se, 5) if se is not None else None),
                                       'sigma_ratio': (round(inc / se, 2) if se else None)})
            print('', flush=True)
            print(f'*** 다양성 선택끼리 비교 (ruleA, D={DIVERSITY_PRIMARY}) — B1 의 다양성 결과 기준 ***',
                  flush=True)
            for r in cross_rows:
                if r['rule'] == HEADLINE_RULE and r['rmsd_min'] == DIVERSITY_PRIMARY:
                    print(f"  {r['set']:20s} k={r['k']}  증분 {r['inc']:+.4f}  "
                          f"SE {r['se']}  {r['sigma_ratio']}σ", flush=True)
        _io.save_csv(out / 'evaluate_sets.csv', set_rows,
                       ('set', 'n_features', 'features', 'outside_catalog'))
        if div_rows:
            _io.save_csv(out / 'evaluate_diversity.csv', div_rows,
                           ('set', 'rule', 'rmsd_min', 'k'))
        if cross_rows:
            _io.save_csv(out / 'evaluate_cross.csv', cross_rows,
                           ('set', 'vs', 'rule', 'rmsd_min', 'k'))
        _io.write_json(out / 'evaluate_report.json', {
            'version': VERSION, 'mode': 'evaluate_only', 'output_dir': str(out),
            'matrix': str(args.matrix), 'sources': sources, 'learner': LEARNER,
            'opens_test': False, 'changes_selection': False,
            'sets': [{'set': r['set'], 'n_features': r['n_features'],
                      'features': r['features'].split(),
                      'outside_catalog': r['outside_catalog'].split()} for r in set_rows],
            'b1_lift_k1': round(b1_lift, 4), 'f3_lift_k1': round(f3_lift, 4),
            'diversity': dinfo, 'elapsed_seconds': time.perf_counter() - started,
            'note': ['선별 규칙을 바꾸지 않는다. 보고 전용이다.',
                     '44 가 후보에서 뺀 열도 집합에 있으면 그대로 평가한다(outside_catalog 에 적는다).']})
        _io.write_json(out / 'RUN_COMPLETE.json', {
            'version': VERSION, 'status': 'EVALUATE_COMPLETE', 'output_dir': str(out),
            'mode': 'evaluate_only', 'sets': [r['set'] for r in set_rows]})
        print('', flush=True)
        print('STATUS: EVALUATE_COMPLETE', flush=True)
        return 0

    # ── 1단계 단독: [affinity, f] vs B1 ──────────────────────────────────────
    print('', flush=True)
    print(f'*** 1단계 단독 — [affinity, f] vs B1, {len(candidates)}개 ***', flush=True)
    single_rows, single_hits = [], {}
    t1 = time.perf_counter()
    for i, f in enumerate(candidates, start=1):
        hits = train_hits((PRIMARY_BASELINE, f), dev, groups_by_thr, args.threads)
        single_hits[f] = hits
        row = summarize(hits, b1, f)
        inc, se = row[f'inc|{PRIMARY_THRESHOLD}|k1'], row[f'se|{PRIMARY_THRESHOLD}|k1']
        row['feature'] = f
        row['category'] = str(catalog.loc[f, 'category'])
        row['passes'] = bool(se is not None and inc >= SINGLE_SIGMA * se)
        row['sigma_ratio'] = (round(inc / se, 2) if se else None)
        single_rows.append(row)
        if i % 10 == 0 or i == len(candidates):
            el = time.perf_counter() - t1
            print(f'  {i}/{len(candidates)} ({el:.0f}s)  최근: {f} 증분 {inc:+.4f} '
                  f'({row["sigma_ratio"]}σ) {"통과" if row["passes"] else ""}', flush=True)
    n_single = len(candidates)
    single_inflation = inflation([r[f'se|{PRIMARY_THRESHOLD}|k1'] for r in single_rows], n_single)
    anchor = [PRIMARY_BASELINE] + [r['feature'] for r in
                                   sorted((r for r in single_rows if r['passes']),
                                          key=lambda r: -r[f'inc|{PRIMARY_THRESHOLD}|k1'])]
    print(f'  단독 통과 {len(anchor) - 1}개 -> anchor {anchor}', flush=True)
    print(f'  (참고) 단독 최대값의 부풀림 추정 {single_inflation:+.4f} — 통과 여부는 각자의 '
          f'{SINGLE_SIGMA}σ 로 판정했고, 이 값은 "최고 단독이 얼마나 낙관적인가"의 눈금', flush=True)
    single_inc_of = {r['feature']: r[f'inc|{PRIMARY_THRESHOLD}|k1'] for r in single_rows}

    # ── 3단계 전진 선택 ──────────────────────────────────────────────────────
    print('', flush=True)
    start_set = [PRIMARY_BASELINE] if args.start == 'empty' else list(anchor)
    print(f'*** 3단계 전진 선택 — 출발 {args.start} ({len(start_set)}개), '
          f'현 집합 대비 증분 >= max({ROUND_SIGMA}σ, 부풀림) ***', flush=True)
    current = list(start_set)
    if len(current) > 1:
        cur_scores = train_scores(current, dev, args.threads)
        cur_hits = hits_from_scores(cur_scores, groups_by_thr)
    else:
        cur_scores = [b1_score]
        cur_hits = {key: b1[key] for key in b1}
    round_rows, trajectory, traj_scores = [], [], []

    def traj_entry(rnd, added, hits_acc):
        return {'round': rnd, 'added': added, 'set': list(current),
                'lift_k1': round(lift_of(hits_acc[P], rand[P]), 4),
                'lift_k3': round(lift_of(hits_acc[(PRIMARY_THRESHOLD, 3)],
                                         rand[(PRIMARY_THRESHOLD, 3)]), 4),
                'lift_k5': round(lift_of(hits_acc[(PRIMARY_THRESHOLD, 5)],
                                         rand[(PRIMARY_THRESHOLD, 5)]), 4)}

    trajectory.append(traj_entry(0, None, cur_hits))
    traj_scores.append(cur_scores)
    print(f"  라운드 0  집합 {len(current)}개  k=1 lift {trajectory[0]['lift_k1']:+.4f}  "
          f"k=5 {trajectory[0]['lift_k5']:+.4f}", flush=True)
    remaining = [f for f in candidates if f not in current]
    stopped_at, honest_final, forced = None, None, 0
    for rnd in range(1, args.max_rounds + 1):
        if not remaining:
            break
        tr = time.perf_counter()
        reuse = (rnd == 1 and args.start == 'empty')     # [affinity, f] 는 1단계와 같은 학습
        trial = []
        for f in remaining:
            hits = single_hits[f] if reuse else train_hits(current + [f], dev, groups_by_thr,
                                                           args.threads)
            inc, se = paired(hits[P], cur_hits[P])
            inc5, _ = paired(hits[(PRIMARY_THRESHOLD, 5)], cur_hits[(PRIMARY_THRESHOLD, 5)])
            trial.append({'round': rnd, 'feature': f, 'inc_k1': round(inc, 4),
                          'se_k1': (round(se, 5) if se is not None else None),
                          'inc_k5': round(inc5, 4), 'hits': hits,
                          'lift_k1': round(lift_of(hits[P], rand[P]), 4)})
        infl = inflation([t['se_k1'] for t in trial], len(trial))
        best = max(trial, key=lambda t: t['inc_k1'])
        floor = max(ROUND_SIGMA * (best['se_k1'] or 0.0), infl)
        accepted = best['inc_k1'] >= floor
        forced_round = False
        if not accepted:
            if stopped_at is None:
                stopped_at, honest_final = rnd, list(current)
            forced_round = forced < args.force_rounds
            if forced_round:
                forced += 1
        for t in trial:
            rr = {k: v for k, v in t.items() if k != 'hits'}
            rr.update({'n_candidates': len(trial), 'inflation': round(infl, 4),
                       'floor': round(floor, 4), 'is_best': t is best,
                       'accepted': bool(accepted and t is best),
                       'forced': bool(forced_round and t is best), 'reused_singles': reuse})
            round_rows.append(rr)
        verdict = '채택' if accepted else ('기록만(force)' if forced_round else '중단')
        print(f"  라운드 {rnd}  후보 {len(trial)}  부풀림 {infl:+.4f}  최고 {best['feature']} "
              f"증분 {best['inc_k1']:+.4f} (SE {best['se_k1']})  문턱 {floor:+.4f}  "
              f"{verdict}  [{time.perf_counter() - tr:.0f}s]", flush=True)
        if not accepted and not forced_round:
            break
        current.append(best['feature'])
        # 채택 집합은 점수가 필요하므로(다양성 평가) 한 번 더 학습합니다. 시드가 같아 같은 점수입니다.
        cur_scores = train_scores(current, dev, args.threads)
        cur_hits = hits_from_scores(cur_scores, groups_by_thr)
        drift = abs(lift_of(cur_hits[P], rand[P]) - best['lift_k1'])
        if drift > 1e-4:
            print(f'  주의: 재학습 lift 가 시험값과 {drift:.5f} 다릅니다(비결정성).', flush=True)
        remaining.remove(best['feature'])
        trajectory.append(traj_entry(rnd, best['feature'], cur_hits))
        traj_scores.append(cur_scores)
        print(f"            집합 {len(current)}개  k=1 {trajectory[-1]['lift_k1']:+.4f}  "
              f"k=5 {trajectory[-1]['lift_k5']:+.4f}", flush=True)
    if honest_final is not None and len(current) != len(honest_final):
        print(f'  force-rounds: 라운드 {stopped_at} 에서 문턱을 못 넘었고 '
              f'{len(current) - len(honest_final)}개를 기록용으로 더 담았습니다. '
              f'최종 집합은 {len(honest_final)}개로 되돌립니다.', flush=True)
        current = list(honest_final)
        if len(current) > 1:
            cur_scores = train_scores(current, dev, args.threads)
            cur_hits = hits_from_scores(cur_scores, groups_by_thr)
        else:
            cur_scores = [b1_score]
            cur_hits = {key: b1[key] for key in b1}
    forward_final = list(current)

    # ── 쌍 탐색 (선택) ──────────────────────────────────────────────────────
    pair_rows, pair_summary = [], {'enabled': args.pair_pool > 0}
    if args.pair_pool > 0:
        print('', flush=True)
        outside = [f for f in candidates if f not in current]
        pool = sorted(outside, key=lambda f: -single_inc_of[f])[:args.pair_pool]
        pairs = list(combinations(pool, 2))
        print(f'*** 쌍 탐색 — 최종 밖 단독 상위 {len(pool)}개, 쌍 {len(pairs)}개 ***', flush=True)
        tp = time.perf_counter()
        for n, (f, g) in enumerate(pairs, start=1):
            hits = train_hits((PRIMARY_BASELINE, f, g), dev, groups_by_thr, args.threads)
            ref_name = f if lift_of(single_hits[f][P], rand[P]) >= lift_of(single_hits[g][P], rand[P]) else g
            inc, se = paired(hits[P], single_hits[ref_name][P])
            inc5, _ = paired(hits[(PRIMARY_THRESHOLD, 5)], single_hits[ref_name][(PRIMARY_THRESHOLD, 5)])
            pair_rows.append({'f': f, 'g': g, 'reference_single': ref_name,
                              'lift_k1': round(lift_of(hits[P], rand[P]), 4),
                              'inc_k1': round(inc, 4),
                              'se_k1': (round(se, 5) if se is not None else None),
                              'inc_k5': round(inc5, 4), 'hits': hits})
            if n % 20 == 0 or n == len(pairs):
                print(f'  {n}/{len(pairs)} ({time.perf_counter() - tp:.0f}s)', flush=True)
        infl_pair = inflation([r['se_k1'] for r in pair_rows], len(pairs))
        for r in pair_rows:
            fl = max(PAIR_SIGMA * (r['se_k1'] or 0.0), infl_pair)
            r['floor'] = round(fl, 4)
            r['passes'] = bool(r['inc_k1'] >= fl)
        passed = [r for r in pair_rows if r['passes']]
        pair_summary.update({'pool': pool, 'n_pairs': len(pairs), 'inflation': round(infl_pair, 4),
                             'passed': [(r['f'], r['g']) for r in passed]})
        print(f'  부풀림 {infl_pair:+.4f} | 통과 쌍 {len(passed)}개', flush=True)
        if passed:
            top = max(passed, key=lambda r: r['inc_k1'])
            with_pair = current + [top['f'], top['g']]
            hits = train_hits(with_pair, dev, groups_by_thr, args.threads)
            inc, se = paired(hits[P], cur_hits[P])
            fl = max(PAIR_SIGMA * (se or 0.0), infl_pair)
            adopt = inc >= fl
            pair_summary.update({'best_pair': (top['f'], top['g']),
                                 'on_final_inc_k1': round(inc, 4),
                                 'on_final_se_k1': (round(se, 5) if se is not None else None),
                                 'on_final_floor': round(fl, 4), 'adopted': bool(adopt)})
            print(f"  최고 쌍 ({top['f']}, {top['g']}) 을 최종에 얹음: 증분 {inc:+.4f} "
                  f"문턱 {fl:+.4f} -> {'채택' if adopt else '기각'}", flush=True)
            if adopt:
                current = with_pair
                cur_scores = train_scores(current, dev, args.threads)
                cur_hits = hits_from_scores(cur_scores, groups_by_thr)
                trajectory.append(traj_entry(len(trajectory), f"pair:{top['f']}+{top['g']}", cur_hits))
                traj_scores.append(cur_scores)
        for r in pair_rows:
            r.pop('hits', None)

    # ── 최종 집합 요약 + 암기 격차 ───────────────────────────────────────────
    final = list(current)
    final_row = summarize(cur_hits, b1, 'final')
    spec = ladder.LEARNERS[LEARNER]
    Xf = devf[final].to_numpy(dtype=np.float32, na_value=np.nan)
    ins = []
    for seed in SEEDS:
        s, _ = ladder.insample_scores(spec, final, Xf, rel, nn2, codes, known, args.threads, seed)
        h = contrast.hit_vectors(groups_by_thr[PRIMARY_THRESHOLD], s)
        ins.append(lift_of(h[(HEADLINE_RULE, 1)].astype(np.float64), rand[P]))
    insample_lift = float(np.mean(ins))
    gap = insample_lift - lift_of(cur_hits[P], rand[P])
    k5_final = lift_of(cur_hits[(PRIMARY_THRESHOLD, 5)], rand[(PRIMARY_THRESHOLD, 5)])
    k5_b1 = lift_of(b1[(PRIMARY_THRESHOLD, 5)], rand[(PRIMARY_THRESHOLD, 5)])

    # ── 다양성 규칙 평가 (학습 없음) ─────────────────────────────────────────
    diversity_rows, diversity_info = [], {'available': False, 'reason': '--no-diversity'}
    if not args.no_diversity:
        print('', flush=True)
        print(f'*** 다양성 규칙 — 고른 pose 와 D Å 미만이면 건너뜀, D ∈ {DIVERSITY_RMSD} ***', flush=True)
        td = time.perf_counter()
        pairwise, diversity_info = load_pairwise(args.consensus_dir, devf)
        if pairwise is None:
            print(f"  생략: {diversity_info['reason']}", flush=True)
        else:
            print(f"  행렬 있는 dev 시스템 {diversity_info['dev_systems_with_matrix']}/"
                  f"{diversity_info['dev_systems']} | 번호 있는 pose "
                  f"{diversity_info['dev_poses_with_index']}/{diversity_info['dev_poses']} "
                  f"[{time.perf_counter() - td:.0f}s]", flush=True)
            groups = groups_by_thr[PRIMARY_THRESHOLD]
            rand_k = {k: rand[(PRIMARY_THRESHOLD, k)] for k in TOPK}
            sets = [('B1', [b1_score]), ('F3', f3_scores)]
            for entry, scores in zip(trajectory, traj_scores):
                sets.append((f"round{entry['round']}:{len(entry['set'])}", scores))
            if final != trajectory[-1]['set']:
                sets.append(('final', cur_scores))
            for label, scores in sets:
                diversity_rows.extend(diversity_table(label, scores, groups, rand_k, pairwise))
            print(f'  집합 {len(sets)}개 평가 [{time.perf_counter() - td:.0f}s]', flush=True)
            for r in diversity_rows:
                if r['rule'] == HEADLINE_RULE and r['rmsd_min'] == DIVERSITY_PRIMARY and r['k'] == 5:
                    print(f"  {r['set']:14s} k=5 ruleA  표준 {r['lift_standard']:+.4f}  "
                          f"다양성 {r['lift_diverse']:+.4f}  증분 {r['inc']:+.4f} "
                          f"({r['sigma_ratio']}σ)", flush=True)

    # ── 자기 점검 ───────────────────────────────────────────────────────────
    checks = []

    def record(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        print(f"  [{'OK ' if ok else 'FAIL'}] {name} — {detail}", flush=True)

    print('', flush=True)
    print('*** 자기 점검 ***', flush=True)
    record('B1 k=1 lift 재현 (40번)', abs(b1_lift - REFERENCE_40['B1_lift_k1']) <= REFERENCE_TOL,
           f'{b1_lift:+.4f} vs {REFERENCE_40["B1_lift_k1"]:+.4f}')
    record(f'F3×{LEARNER} 재현 (40번 칸 12)',
           abs(f3_lift - REFERENCE_40['F3_small_mono_lift_k1']) <= REFERENCE_TOL,
           f'{f3_lift:+.4f} vs {REFERENCE_40["F3_small_mono_lift_k1"]:+.4f}')
    record('eligible 2.0Å == 2877', n_sys[PRIMARY_THRESHOLD] == 2877, str(n_sys[PRIMARY_THRESHOLD]))
    leaked = [f for f in EXPECTED_CONSTANTS if f in feats]
    record('후보에 시스템 내 상수 feature 없음', not leaked,
           f'후보 {len(feats)}개' + (f', 새어 들어온 것 {leaked}' if leaked else ''))
    if excluded:
        still = [f for f in excluded if f in candidates or f in final]  # 둘 다 비어야 정상
        record('--exclude 한 feature 가 후보·최종 어디에도 없음', not still,
               f'{len(excluded)}개 제외' + (f', 남아 있음 {still}' if still else ''))
    if honest_final is not None:
        record('force-rounds 가 최종 집합을 바꾸지 않음', forward_final == honest_final,
               f'중단 라운드 {stopped_at}, 최종 {len(forward_final)}개, '
               f'기록용 추가 {forced}라운드')
    if diversity_rows:
        # 덮임은 상태를 바꾸지 않는 참고 정보입니다(41번이 건너뛴 시스템은 건너뛰기 없이 평가됨).
        cover = diversity_info['dev_systems_with_matrix'] / max(diversity_info['dev_systems'], 1)
        print(f"  [참고] 다양성 행렬 덮임 {cover:.1%} "
              f"({diversity_info['dev_systems_with_matrix']}/{diversity_info['dev_systems']} 시스템)",
              flush=True)
    failed = [c['check'] for c in checks if not c['ok']]

    # ── 판정 제안 ───────────────────────────────────────────────────────────
    div_primary = None
    for r in diversity_rows:
        if (r['set'] in ('final', f'round{trajectory[-1]["round"]}:{len(trajectory[-1]["set"])}')
                and r['rule'] == HEADLINE_RULE and r['rmsd_min'] == DIVERSITY_PRIMARY and r['k'] == 5):
            div_primary = r
    reasons = [
        f'단독 통과 {len(anchor) - 1}개 / {n_single}개 (문턱 {SINGLE_SIGMA}σ).',
        f'출발 {args.start} ({len(start_set)}개) -> 전진 선택으로 {len(forward_final) - len(start_set)}개 '
        f'추가, {sum(1 for t in trajectory if t["added"] and not str(t["added"]).startswith("pair:"))}라운드.',
        (f"쌍 탐색: {pair_summary.get('n_pairs')}쌍 중 통과 {len(pair_summary.get('passed', []))}, "
         f"최종에 얹어 {'채택' if pair_summary.get('adopted') else '기각 또는 없음'}.")
        if pair_summary['enabled'] else '쌍 탐색 안 함(--pair-pool 0).',
        f'최종 {len(final)}개: k=1 lift {final_row[f"lift|{PRIMARY_THRESHOLD}|k1"]:+.4f} '
        f'(B1 {b1_lift:+.4f}, 증분 {final_row[f"inc|{PRIMARY_THRESHOLD}|k1"]:+.4f} '
        f'± {final_row[f"se|{PRIMARY_THRESHOLD}|k1"]}).',
        f'k=5: 최종 {k5_final:+.4f} vs B1 {k5_b1:+.4f} — '
        + ('B1 이상.' if k5_final >= k5_b1 else '**B1 미만. 산출물은 Top-5 이므로 사람이 판단해야 한다.**'),
        f'암기 격차 {gap:+.4f} (in-sample {insample_lift:+.4f}).']
    if div_primary is not None:
        reasons.append(f"다양성 규칙(D={DIVERSITY_PRIMARY}Å, ruleA, k=5): 최종 집합 표준 "
                       f"{div_primary['lift_standard']:+.4f} -> {div_primary['lift_diverse']:+.4f} "
                       f"(증분 {div_primary['inc']:+.4f}, {div_primary['sigma_ratio']}σ). "
                       + ('2σ 이상 회복 — 선택 규칙으로 채택할 근거.' if (div_primary['sigma_ratio'] or 0) >= 2
                          else '2σ 미만 — 선택 규칙만으로는 k=5 를 못 살린다.'))
    if len(final) == 1:
        side = 'nothing_beats_affinity'
        recommend = ('어떤 feature 도 affinity 위에 2σ 를 보태지 못했다. 새 feature 세 계열도 '
                     '검출 한계 아래다. 산출물은 affinity 단독이며, 다음은 해상도(데이터 크기)나 '
                     '과제 정의를 다시 보는 것이다.')
    elif final_row[f'inc|{PRIMARY_THRESHOLD}|k1'] >= 0.03:
        side = 'clear_gain'
        recommend = (f'최종 집합이 B1 대비 +0.03 이상 — test 718 의 검출 한계(≈0.03)를 넘을 '
                     f'가능성이 있다. 동결 단계로 굳히고 test 를 한 번 연다.')
    else:
        side = 'gain_below_test_resolution'
        recommend = (f'dev 에서는 유의하나 증분이 test 718 의 해상도(≈0.03) 아래다. 굳혀서 열면 '
                     f'B1 과 구분되지 않을 가능성이 크다. 열지 말지는 사람이 정한다.')

    print('', flush=True)
    print('*** 판정 ***', flush=True)
    for line in reasons:
        print('  ' + line, flush=True)
    print(f'  최종 집합: {final}', flush=True)
    print(f'  제안: {side} — {recommend}', flush=True)
    print('  최종 결정은 사람이 합니다.', flush=True)

    # ── 출력 ────────────────────────────────────────────────────────────────
    single_cols = ['feature', 'category', 'passes', 'sigma_ratio'] + \
        [c for c in single_rows[0] if c not in ('feature', 'category', 'passes', 'sigma_ratio', 'set')]
    _io.save_csv(out / 'singles.csv',
                   [{k: r.get(k) for k in single_cols} for r in
                    sorted(single_rows, key=lambda r: -r[f'inc|{PRIMARY_THRESHOLD}|k1'])],
                   tuple(single_cols))
    _io.save_csv(out / 'forward_rounds.csv', round_rows,
                   ('round', 'feature', 'inc_k1', 'se_k1', 'inc_k5', 'lift_k1', 'n_candidates',
                    'inflation', 'floor', 'is_best', 'accepted', 'forced', 'reused_singles'))
    if pair_rows:
        _io.save_csv(out / 'pairs.csv', sorted(pair_rows, key=lambda r: -r['inc_k1']),
                       ('f', 'g', 'reference_single', 'lift_k1', 'inc_k1', 'se_k1', 'inc_k5',
                        'floor', 'passes'))
    if diversity_rows:
        _io.save_csv(out / 'diversity.csv', diversity_rows,
                       ('set', 'rule', 'rmsd_min', 'k', 'lift_standard', 'lift_diverse', 'inc',
                        'se', 'sigma_ratio'))
    _io.write_json(out / 'final_feature_set.json', {
        'features': final, 'order_matters': False, 'learner': LEARNER,
        'learner_spec': ladder.LEARNERS[LEARNER],
        'monotone_direction': {f: ladder.MONO_DIRECTION.get(f, 0) for f in final},
        'start': args.start, 'start_set': start_set, 'anchor': anchor,
        'added_by_forward_selection': forward_final[len(start_set):],
        'added_by_pair_search': final[len(forward_final):],
        'trajectory': trajectory, 'source_matrix': str(args.matrix)})
    changed = []
    for source in sources:
        try:
            info = Path(source['path']).stat()
            if (info.st_size, info.st_mtime_ns) != (source['size_bytes'], source['mtime_ns']):
                changed.append(source['path'])
        except OSError:
            changed.append(source['path'])
    status = 'RESELECT_COMPLETE' if (not failed and not changed) else 'CHECK_REQUIRED'
    report = {
        'version': VERSION, 'status': status, 'output_dir': str(out),
        'preregistration': list(PREREGISTRATION), 'opens_test': False,
        'matrix': str(args.matrix), 'sources': sources,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'support_sha256': {_l40_path.name: hashlib.sha256(_l40_path.read_bytes()).hexdigest()},
        'python': sys.executable, 'xgboost': xgboost.__version__,
        'constants': {'SINGLE_SIGMA': SINGLE_SIGMA, 'ROUND_SIGMA': ROUND_SIGMA,
                      'PAIR_SIGMA': PAIR_SIGMA, 'MAX_ROUNDS': MAX_ROUNDS, 'SEEDS': list(SEEDS),
                      'LEARNER': LEARNER, 'DIVERSITY_RMSD': list(DIVERSITY_RMSD),
                      'DIVERSITY_PRIMARY': DIVERSITY_PRIMARY},
        'args': {'start': args.start, 'pair_pool': args.pair_pool,
                 'no_diversity': args.no_diversity, 'consensus_dir': str(args.consensus_dir),
                 'max_candidates': args.max_candidates, 'quick': args.quick},
        'candidates': len(feats), 'compared': n_single, 'dropped_by_select_features': dropped,
        'b1': {'lift_k1': round(b1_lift, 4), 'lift_k5': round(k5_b1, 4),
               'reading': direction[PRIMARY_BASELINE]['reading']},
        'f3_reference': {'lift_k1': round(f3_lift, 4)},
        'singles_passed': anchor[1:], 'single_inflation_estimate': round(single_inflation, 4),
        'anchor': anchor, 'start_set': start_set, 'forward_added': forward_final[len(start_set):],
        'pair_search': pair_summary, 'trajectory': trajectory,
        'diversity': diversity_info,
        'final': {'features': final, 'n': len(final), **final_row,
                  'insample_lift_k1': round(insample_lift, 4), 'memorization_gap': round(gap, 4),
                  'k5_vs_b1': round(k5_final - k5_b1, 4)},
        'verdict': {'side': side, 'reasons': reasons, 'recommendation': recommend,
                    'decided_by_human': True},
        'selfcheck': checks, 'selfcheck_failed': failed, 'changed_sources': changed,
        'elapsed_seconds': time.perf_counter() - started,
        'limitations': [
            '전진 선택은 한 번에 하나씩만 더한다. 쌍 탐색(--pair-pool)은 최종 집합 밖 상위 N 개로 한정된다.',
            'dev OOF 의 검출 한계(2σ ≈ 0.01)와 test 718 의 한계(≈0.03)가 다르다. dev 통과가 '
            'test 통과를 보장하지 않는다.',
            '단독·전진·쌍 모두 k=1 로 판정한다. k=5 는 보고만 한다.',
            '다양성 규칙은 41번이 쌍 RMSD 를 낸 시스템에서만 작동하고, 거리를 모르는 pose 는 건너뛰지 않는다.']}
    _io.write_json(out / 'reselect_report.json', report)
    _io.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': status, 'output_dir': str(out),
        'final_features': final, 'n_final': len(final), 'verdict_side': side,
        'selfcheck_failed': failed, 'sources_unchanged': not changed,
        'elapsed_seconds': round(time.perf_counter() - started, 2)})
    print('', flush=True)
    print(f'RUN_COMPLETE — {time.perf_counter() - started:.0f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='고친 규칙으로 feature 재선별: 단독 2σ → 부풀림 → 전진 선택 (→ 쌍 탐색, 다양성 규칙). dev 만.')
    parser.add_argument('--matrix', type=Path, default=DEFAULT_MATRIX, help='44번 출력 폴더')
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--exclude', type=str, default='',
                        help='후보에서 뺄 feature 이름들(쉼표). 기준선은 뺄 수 없습니다.')
    parser.add_argument('--force-rounds', type=int, default=0,
                        help='중단된 뒤에도 N 라운드 더 돌아 기록만 남깁니다. 최종 집합은 안 바뀝니다.')
    parser.add_argument('--max-rounds', type=int, default=MAX_ROUNDS,
                        help=f'전진 선택 최대 라운드(기본 {MAX_ROUNDS}).')
    parser.add_argument('--start', choices=('anchor', 'empty'), default='anchor',
                        help='전진 선택 출발 집합. anchor = 단독 통과 합집합(first), empty = [affinity].')
    parser.add_argument('--pair-pool', type=int, default=0,
                        help='최종 집합 밖 단독 상위 N 개로 쌍 탐색. 0 이면 안 함.')
    parser.add_argument('--consensus-dir', type=Path, default=DEFAULT_CONSENSUS_DIR,
                        help='41번 출력 폴더(pairwise_rmsd.parquet, consensus_features.parquet).')
    parser.add_argument('--no-diversity', action='store_true', help='다양성 규칙 평가를 건너뜀.')
    parser.add_argument('--evaluate-only', action='store_true',
                        help='선별하지 않고 이름 붙인 집합만 같은 눈금으로 평가(보고 전용).')
    parser.add_argument('--set', action='append', metavar='NAME=f1,f2',
                        help='평가할 집합. 여러 번 줄 수 있습니다.')
    parser.add_argument('--union-run', type=Path, default=None,
                        help='34번 폴더. final_feature_set.json 에서 A 집합을 읽습니다.')
    parser.add_argument('--reselect-run', type=Path, default=None,
                        help='45번 폴더. final_feature_set.json 에서 B 집합을 읽습니다.')
    parser.add_argument('--max-candidates', type=int, default=None,
                        help='빠른 점검용: 앞에서 N개만 비교. 본실행에서는 주지 않는다.')
    parser.add_argument('--quick', action='store_true',
                        help='빠른 점검용: 시드 1개. 본실행에서는 주지 않는다.')
    args = parser.parse_args()
    args.matrix = args.matrix.absolute()
    args.consensus_dir = args.consensus_dir.absolute()
    run(args)


if __name__ == '__main__':
    main()
