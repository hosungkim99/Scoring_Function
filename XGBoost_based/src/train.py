#!/usr/bin/env python3
"""학습·OOF·대조군. 29·30·32번에서 옮겼습니다.

29~45번은 각자 앞 번호를 불러 이 함수들에 닿았습니다(45번을 돌리면 15단계가 함께
실행됐습니다). 공유되는 부분만 여기로 옮겨 그 사슬을 끊었습니다.

    29번에서  group_layout · zscore_within_group · per_system_auc
    30번에서  pairable_systems · booster_effective_params · build_ranker
    32번에서  prepare_groups · group_randoms · evaluate_scores · evaluate_controls · train_oof

함수 본문은 그대로 옮겼습니다. 단 **다른 모듈을 거쳐 부르던 네 곳**은 찾는 자리만
바꿨습니다(부르는 함수 자체는 같은 객체입니다):

    ranking.group_layout      -> group_layout        (이제 같은 파일)
    graded.pairable_systems   -> pairable_systems    (이제 같은 파일)
    graded.build_ranker       -> build_ranker        (이제 같은 파일)
    baseline.random_topk      -> _matrix.random_topk (src/matrix.py)

쓰는 쪽:
    _train = _paths.load_src('train')
    train_oof = _train.train_oof
"""
import importlib.util
import json
from pathlib import Path

# common/paths.py 를 위로 올라가며 찾습니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
_paths_file = next((d / 'pipeline' / 'common' / 'paths.py'
                    for d in Path(__file__).resolve().parents
                    if (d / 'pipeline' / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('pipeline/common/paths.py 를 찾지 못했습니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)

_matrix = _paths.load_src('matrix')
_rules = _paths.load_src('rules')
_evaluate = _paths.load_common('evaluate')

TOPK = _matrix.TOPK
HARD_CUT = _rules.HARD_CUT
HEADLINE_K = _rules.HEADLINE_K
RULES = _evaluate.RULES
hits_from_order = _evaluate.hits_from_order


def group_layout(sorted_codes):
    """시스템별 시작 위치와 크기. 입력은 시스템 코드 오름차순으로 정렬되어 있어야 합니다."""
    import numpy as np
    uniq, starts, sizes = np.unique(sorted_codes, return_index=True, return_counts=True)
    return uniq, starts, sizes


def zscore_within_group(X, starts, sizes):
    """시스템 단위 z-score. 결측은 결측으로 남기고, 시스템 내 상수는 0으로 둡니다.

    reduceat로 그룹 합을 한 번에 구합니다. 시스템 안에서 상수인 feature는 표준편차가 0이라
    z-score가 정의되지 않는데, 이는 '이 타깃 안에서 구별 정보가 없다'는 뜻이므로 0을 줍니다.
    결측에 0을 주면 '평균값'이라는 거짓 정보가 되므로 결측은 NaN으로 유지합니다.
    """
    import numpy as np
    out = np.empty_like(X, dtype=np.float32)
    # 열을 쪼개 처리합니다. 36.8만 x 57을 float64로 한 번에 다루면 메모리가 불필요하게 큽니다.
    step = 16
    for lo in range(0, X.shape[1], step):
        block = X[:, lo:lo + step].astype(np.float64, copy=True)
        valid = ~np.isnan(block)
        filled = np.where(valid, block, 0.0)
        cnt = np.add.reduceat(valid.astype(np.float64), starts, axis=0)
        s1 = np.add.reduceat(filled, starts, axis=0)
        s2 = np.add.reduceat(filled * filled, starts, axis=0)
        safe = np.maximum(cnt, 1.0)
        mean = s1 / safe
        std = np.sqrt(np.maximum(s2 / safe - mean * mean, 0.0))
        usable = (cnt >= 2) & (std > 1e-12)
        mean_r = np.repeat(mean, sizes, axis=0)
        std_r = np.repeat(std, sizes, axis=0)
        usable_r = np.repeat(usable, sizes, axis=0)
        z = np.where(usable_r, (block - mean_r) / np.where(std_r > 0, std_r, 1.0), 0.0)
        out[:, lo:lo + step] = np.where(valid, z, np.nan).astype(np.float32)
    return out


def per_system_auc(codes, y, score, usable):
    """시스템 내 AUC의 평균. 28번의 전역 AUC가 사람을 속였으므로 이쪽을 주지표로 둡니다."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    frame = pd.DataFrame({'sys': codes[usable], 'y': y[usable], 's': score[usable]})
    vals = []
    for _, grp in frame.groupby('sys', sort=False):
        if grp['y'].nunique() < 2 or grp['s'].isna().all():
            continue
        vals.append(roc_auc_score(grp['y'], grp['s'].fillna(grp['s'].min() - 1.0)))
    if not vals:
        return None, 0
    return float(np.mean(vals)), len(vals)


def pairable_systems(codes, rel, mask):
    """쌍이 하나라도 생기는 시스템. 등급이 전부 같으면 기울기가 0이라 학습에 기여하지 않습니다."""
    import numpy as np
    import pandas as pd
    agg = pd.Series(rel[mask]).groupby(codes[mask], sort=False).agg(['min', 'max'])
    dead = agg.index[agg['min'] == agg['max']].to_numpy()
    return int((agg['min'] != agg['max']).sum()), dead


def booster_effective_params(model, keys):
    """부스터가 실제로 적용한 인자를 확인합니다.

    xgboost는 모르는 인자를 조용히 무시할 수 있습니다. ndcg_exp_gain이 먹지 않았는데 먹은 줄
    알면 결과 해석이 틀어지므로, 설정을 꺼내 직접 확인합니다.
    """
    found = {}

    def walk(node):
        if isinstance(node, dict):
            for key, val in node.items():
                if key in keys and not isinstance(val, (dict, list)):
                    found[key] = val
                walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    try:
        walk(json.loads(model.get_booster().save_config()))
    except Exception as exc:
        found['_error'] = f'{type(exc).__name__}: {exc}'
    return found


def build_ranker(args):
    """등급 relevance를 선형 이득으로 다루고 리스트 상단에 집중하는 랭커."""
    from xgboost import XGBRanker
    return XGBRanker(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.learning_rate, subsample=0.8, colsample_bytree=0.8,
        tree_method='hist', n_jobs=args.threads, random_state=args.seed,
        objective='rank:ndcg', eval_metric=f'ndcg@{TOPK}',
        lambdarank_pair_method='topk',
        lambdarank_num_pair_per_sample=max(TOPK, 8),
        # 기본 지수 이득은 <1A을 1~2A의 2배로 봅니다. 둘 다 성공인 우리 지표에는 선형이 맞습니다.
        ndcg_exp_gain=False)


def prepare_groups(dev, codes):
    """시스템별 배열을 미리 잘라 둡니다. 설정마다 groupby를 반복하지 않기 위함입니다."""
    import numpy as np
    _, starts, sizes = group_layout(codes)
    nn_all = dev['near_native'].to_numpy()
    gen_all = dev['model'].to_numpy()
    tie_all = dev['_tie'].to_numpy()
    sid_all = dev['system_id'].to_numpy()
    groups = []
    for start, size in zip(starts, sizes):
        sl = slice(int(start), int(start) + int(size))
        nn = nn_all[sl]
        m = int(nn.sum())
        if m == 0:
            continue
        groups.append({'system_id': sid_all[start], 'start': int(start), 'size': int(size),
                       'nn': nn, 'gen': gen_all[sl], 'tie': tie_all[sl], 'm': m})
    return groups


def group_randoms(groups, topk):
    """시스템별 해석식 무작위 성공확률. 난이도 축과 기준선으로 씁니다."""
    for g in groups:
        g['rand'] = {k: _matrix.random_topk(g['size'], g['m'], k) for k in topk}
    return groups


def evaluate_scores(groups, score, topk):
    """모델 점수로 규칙 x k 성공률과 어려운 층 성공률을 계산합니다."""
    import numpy as np
    kmax = max(topk)
    total = {(r, k): 0.0 for r in RULES for k in topk}
    hard = {(r, k): 0.0 for r in RULES for k in topk}
    n_hard = 0
    for g in groups:
        chunk = score[g['start']:g['start'] + g['size']]
        chunk = np.where(np.isnan(chunk), -np.inf, chunk)
        order = np.lexsort((g['tie'], -chunk))
        got = hits_from_order(g, order, topk, kmax)
        is_hard = g['rand'][HEADLINE_K] < HARD_CUT
        if is_hard:
            n_hard += 1
        for key, val in got.items():
            total[key] += float(val)
            if is_hard:
                hard[key] += float(val)
    n = len(groups)
    return ({key: val / n for key, val in total.items()},
            {key: (val / n_hard if n_hard else None) for key, val in hard.items()},
            n_hard)


def evaluate_controls(groups, topk, shuffles, seed):
    """모델 점수를 쓰지 않는 대조군. 설정과 무관하므로 한 번만 계산합니다."""
    import numpy as np
    kmax = max(topk)
    rng = np.random.default_rng(seed)
    pseudo = {(r, k): 0.0 for r in RULES for k in topk}
    shuf = {(r, k): 0.0 for r in RULES for k in topk}
    analytic = {k: 0.0 for k in topk}
    hard_analytic = {k: 0.0 for k in topk}
    hard_shuf = {(r, k): 0.0 for r in RULES for k in topk}
    n_hard = 0
    for g in groups:
        is_hard = g['rand'][HEADLINE_K] < HARD_CUT
        if is_hard:
            n_hard += 1
        for k in topk:
            analytic[k] += g['rand'][k]
            if is_hard:
                hard_analytic[k] += g['rand'][k]
        got = hits_from_order(g, np.argsort(g['tie'], kind='mergesort'), topk, kmax)
        for key, val in got.items():
            pseudo[key] += float(val)
        acc = {key: 0.0 for key in shuf}
        for _ in range(shuffles):
            got = hits_from_order(g, rng.permutation(g['size']), topk, kmax)
            for key, val in got.items():
                acc[key] += float(val)
        for key, val in acc.items():
            shuf[key] += val / shuffles
            if is_hard:
                hard_shuf[key] += val / shuffles
    n = len(groups)
    return {
        'analytic': {k: v / n for k, v in analytic.items()},
        'hard_analytic': {k: (v / n_hard if n_hard else None)
                          for k, v in hard_analytic.items()},
        'pseudorandom': {key: v / n for key, v in pseudo.items()},
        'shuffle': {key: v / n for key, v in shuf.items()},
        'hard_shuffle': {key: (v / n_hard if n_hard else None)
                         for key, v in hard_shuf.items()},
        'systems': n, 'hard_systems': n_hard}


def train_oof(X, rel, codes, fold_of, known, folds, feat_idx, args):
    """주어진 feature 부분집합으로 out-of-fold 점수와 평균 중요도를 만듭니다."""
    import numpy as np
    sub = X[:, feat_idx] if feat_idx is not None else X
    score = np.full(X.shape[0], np.nan, dtype=np.float64)
    imp = np.zeros(sub.shape[1], dtype=np.float64)
    groups_used = []
    for k in folds:
        tr = (fold_of != k) & known
        va = fold_of == k
        _, dead = pairable_systems(codes, rel, tr)
        if dead.size:
            tr = tr & ~np.isin(codes, dead)
        model = build_ranker(args)
        model.fit(sub[tr], rel[tr], qid=codes[tr])
        score[va] = model.predict(sub[va])
        groups_used.append(int(np.unique(codes[tr]).size))
        got = getattr(model, 'feature_importances_', None)
        if got is not None and len(got) == sub.shape[1]:
            imp += np.asarray(got, dtype=np.float64)
    return score, imp / len(folds), groups_used
