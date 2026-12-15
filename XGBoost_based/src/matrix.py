#!/usr/bin/env python3
"""feature 행렬의 열 규약과 기본 모델. 28번에서 옮겼습니다.

28번은 "기준 모델"을 만드는 단계 스크립트이면서 동시에 29~45번이 쓰는 함수 창고였습니다.
그래서 45번을 돌리면 28번까지 15단계가 줄줄이 실행됐습니다. 공유되는 부분만 여기로
옮겨 그 사슬을 끊었습니다. **코드는 한 줄도 바꾸지 않고 그대로 옮겼습니다.**
단 하나, BASE 만은 파일 위치가 바뀌었으므로 올라가는 단계 수를 고쳤습니다(아래 참고).

쓰는 쪽:
    _matrix = _paths.load_src('matrix')
    KEYS = _matrix.KEYS
"""
from math import comb
from pathlib import Path

# 산출물 뿌리. 이 파일은 XGBoost_based/src/ 에 있으므로 한 단계 위가 XGBoost_based/ 입니다.
# 28번 안에 있을 때는 pipeline/03_train/ 기준이라 parents[2] 였습니다. 가리키는 폴더는
# 같습니다(XGBoost_based/out). 옮기면서 값이 달라지지 않았는지는 아래에서 확인합니다.
BASE = Path(__file__).resolve().parents[1] / 'out'


KEYS = ['system_id', 'model', 'seed', 'sample']


DEFAULT_MATRIX = BASE / 'feature_matrix_all' / '26_run_integrate_all_final'


TOPK = 5


# 난이도 층: 무작위 Top-5 성공확률 구간(결과를 보기 전에 고정).
STRATA = [('very_hard', 0.0, 0.1), ('hard', 0.1, 0.3), ('medium', 0.3, 0.5),
          ('easy', 0.5, 0.8), ('very_easy', 0.8, 1.01)]


# 값 범위 점검 규칙: (이름 판별 함수, 규칙 이름, 위반 판별 함수).
QA_RULES = [
    (lambda n: n.startswith('affinity'), 'binding_energy_should_be_negative', lambda s: s > 0),
    (lambda n: 'probability' in n, 'probability_in_0_1', lambda s: (s < 0) | (s > 1)),
    (lambda n: 'fraction' in n, 'fraction_in_0_1', lambda s: (s < 0) | (s > 1)),
    (lambda n: any(k in n for k in ('_count', 'pairs', 'atoms', 'residues', 'sasa', 'dist', 'bonds')),
     'should_be_non_negative', lambda s: s < 0),
]


def random_topk(n, m, k=TOPK):
    """크기 n 풀에 near-native m개일 때 무작위 Top-k가 하나 이상 포함할 확률."""
    if m <= 0:
        return 0.0
    if n <= k:
        return 1.0
    return 1.0 - comb(n - m, k) / comb(n, k)


def build_model(args):
    """결측을 그대로 처리하는 부스팅 구현을 고릅니다(xgboost > lightgbm > sklearn)."""
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=args.n_estimators, max_depth=args.max_depth,
            learning_rate=args.learning_rate, subsample=0.8, colsample_bytree=0.8,
            tree_method='hist', n_jobs=args.threads, eval_metric='logloss',
            random_state=args.seed), 'xgboost'
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=args.n_estimators, max_depth=args.max_depth,
            learning_rate=args.learning_rate, subsample=0.8, colsample_bytree=0.8,
            n_jobs=args.threads, random_state=args.seed, verbose=-1), 'lightgbm'
    except ImportError:
        pass
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=args.n_estimators, max_depth=args.max_depth,
        learning_rate=args.learning_rate, random_state=args.seed), 'sklearn_hist'


def select_features(frame, catalog, exclude_categories):
    """수치형이고 정보량이 있는 feature만 고르고, 제외 사유를 모두 남깁니다."""
    import pandas as pd
    chosen, dropped = [], []
    for name, row in catalog.iterrows():
        cat = str(row['category'])
        if cat in exclude_categories:
            dropped.append({'feature': name, 'category': cat, 'reason': 'category_excluded'})
        elif name not in frame.columns:
            dropped.append({'feature': name, 'category': cat, 'reason': 'missing_column'})
        elif not pd.api.types.is_numeric_dtype(frame[name]):
            dropped.append({'feature': name, 'category': cat, 'reason': 'not_numeric'})
        elif int(frame[name].notna().sum()) == 0:
            dropped.append({'feature': name, 'category': cat, 'reason': 'all_null'})
        elif int(frame[name].dropna().nunique()) <= 1:
            dropped.append({'feature': name, 'category': cat, 'reason': 'constant'})
        else:
            chosen.append(name)
    return chosen, dropped


def value_qa(frame, feats, catalog):
    """값 범위 이상을 점검합니다(자동 삭제하지 않고 보고만 합니다)."""
    import numpy as np
    import pandas as pd
    rows = []
    for name in feats:
        # parquet에서 온 nullable 확장 dtype(Int64/boolean)은 np.isinf가 받지 않으므로
        # 먼저 평범한 수치형으로 강제 변환합니다.
        vals = pd.to_numeric(frame[name], errors='coerce').dropna()
        if vals.empty:
            continue
        n_inf = int(np.isinf(vals).sum())
        finite = vals[np.isfinite(vals)]
        n_extreme = int((finite.abs() > 1e6).sum()) if not finite.empty else 0
        rule, n_violation = None, 0
        for matches, rule_name, violates in QA_RULES:
            if matches(name):
                rule = rule_name
                n_violation = int(violates(finite).sum()) if not finite.empty else 0
                break
        if n_inf or n_extreme or n_violation:
            rows.append({'feature': name, 'category': str(catalog.loc[name, 'category']),
                         'rule': rule, 'n_inf': n_inf, 'n_extreme': n_extreme,
                         'n_rule_violation': n_violation,
                         'min': round(float(finite.min()), 4) if not finite.empty else None,
                         'max': round(float(finite.max()), 4) if not finite.empty else None})
    return rows


def topk_success(group, score_col='score', near_col='near_native'):
    """점수 내림차순 Top-5에 near-native가 있는지(동점은 해시로 결정적 처리)."""
    ordered = group.sort_values([score_col, '_tie'], ascending=[False, True],
                                na_position='last', kind='mergesort')
    return bool(ordered.head(TOPK)[near_col].to_numpy().any())
