#!/usr/bin/env python3
"""XGBoost 쪽 적합. 한 fold를 받아 평가분 점수를 돌려준다.

평가 장비(지표 · fold · bootstrap)는 ../../shared/src/eval_core.py 에 있고
여기서는 건드리지 않는다. 그래야 Linear 쪽과 **같은 표에 나란히** 놓을 수 있다.

2026-12 에 shared/pipeline/4_train_full.py 에서 갈라져 나왔다. within_pct ·
grade_within · fit_xgb 는 그때 한 글자도 바꾸지 않았다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def within_pct(A, g):
    """타겟 안에서의 백분위(0~1). 트리 모델에서 중심화 대신 쓸 수 있는 표현이다.
    극단값에 둔감하고, 분기 임계값이 모든 타겟에서 같은 뜻을 가진다
    (< 0.1 이면 "이 타겟 상위 10%"). 결측은 NaN으로 남겨 xgboost가 직접
    분기 방향을 정하게 둔다."""
    return pd.DataFrame(A).groupby(g.inv).rank(pct=True, method="average").values


def grade_within(y_good, g, n_grades):
    """랭킹 목적함수가 쓰는 relevance 등급(0 ~ n_grades-1). 타겟 안에서의
    백분위를 등급으로 자른다. 좋을수록 큰 값이다."""
    pct = pd.Series(y_good).groupby(g.inv).rank(pct=True, method="average").values
    return np.clip((pct * n_grades).astype(int), 0, n_grades - 1).astype(float)


def fit_xgb(Xtr, Xte, y_good_tr, y_reg_tr, gtr, feats, args):
    """한 fold를 xgboost로 학습하고 평가분 점수를 돌려준다.

    랭킹 목적함수(rank:*)를 쓰면 타겟 하나를 그룹 하나로 주어 **그룹 안에서의
    순서**만 학습한다. 우리가 재는 것(타겟 안 1등 적중)과 손실 함수가 같아진다.
    회귀 목적함수를 쓰면 기존 Ridge와 같은 목표값(타겟 내 중심화된 -log1p)을
    맞히되 비선형·상호작용을 쓴다.

    돌려주는 두 번째 값은 gain 중요도다. 선형 가중치와 뜻이 다르므로 해석에
    쓰지 말고 규모 비교에만 쓴다."""
    import xgboost as xgb

    params = {"eta": args.xgb_eta, "max_depth": args.xgb_depth,
              "min_child_weight": args.xgb_min_child,
              "subsample": args.xgb_subsample,
              "colsample_bytree": args.xgb_colsample,
              "lambda": args.xgb_lambda, "tree_method": "hist",
              "nthread": args.xgb_threads, "seed": args.seed,
              "objective": args.xgb_objective}

    names = list(feats)
    if args.xgb_objective.startswith("rank"):
        # 랭킹은 같은 그룹의 행이 붙어 있어야 한다. 타겟 순으로 재배열한다.
        o = np.argsort(gtr.inv, kind="stable")
        sizes = np.bincount(gtr.inv, minlength=gtr.n).astype(int)
        lab = grade_within(y_good_tr, gtr, args.xgb_grades)[o]
        dtr = xgb.DMatrix(Xtr[o], label=lab, feature_names=names)
        dtr.set_group(sizes)
        params["eval_metric"] = "ndcg@1"
        params["lambdarank_pair_method"] = args.xgb_pair_method
        params["lambdarank_num_pair_per_sample"] = args.xgb_pairs
    else:
        lab = gtr.centre(y_reg_tr[:, None]).ravel()
        dtr = xgb.DMatrix(Xtr, label=lab, feature_names=names)

    bst = xgb.train(params, dtr, num_boost_round=args.xgb_rounds)

    def predict(M):
        return bst.predict(xgb.DMatrix(M, feature_names=names))

    pred = predict(Xte)
    gain = bst.get_score(importance_type="gain")
    imp = np.array([gain.get(c, 0.0) for c in names], float)
    tot = imp.sum()
    return pred, (imp / tot if tot > 0 else imp), predict


def fit_xgb_fold(kind, Xc, Xtr, Xte, tr, te, gtr, gte, y_good, y_reg, feats, args):
    """cv_scores 의 xgb 가지. 표현을 고른 뒤 fit_xgb 에 넘긴다.

    'centred' 는 Ridge 와 똑같은 입력(타겟 내 중심화·정규화)이라 **모델 효과만**
    분리된다. 'pct' 는 타겟 내 백분위로, 트리에 더 맞는 표현이다.

    돌려주는 Xb 는 평가분의 실제 입력이다. permutation importance 가 같은 표현
    위에서 섞어야 하므로 호출한 쪽으로 넘긴다."""
    if kind[1] == "pct":
        Xa, Xb = within_pct(Xc[tr], gtr), within_pct(Xc[te], gte)
    else:
        Xa, Xb = Xtr, Xte
    pred, imp, predict = fit_xgb(Xa, Xb, y_good[tr], y_reg[tr], gtr, feats, args)
    return pred, imp, predict, Xb
