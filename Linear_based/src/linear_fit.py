#!/usr/bin/env python3
"""Linear 쪽 적합 — Ridge · top-k · decorrelated top-k · random top-k · pairwise.

평가 장비(지표 · fold · bootstrap)는 ../../shared/src/eval_core.py 에 있고
여기서는 건드리지 않는다. 그래야 XGBoost 쪽과 **같은 표에 나란히** 놓을 수 있다.

2026-12 에 shared/pipeline/4_train_full.py 의 cv_scores 안에 인라인으로 있던
가지를 함수로 꺼냈다. 식과 상수, 난수 소비 순서는 그대로다.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from eval_core import sample_pairs, select_decorrelated, within_corr


def ridge_coef(X, y, alpha):
    """절편 없는 Ridge 가중치. 타겟 안에서 이미 중심화했으므로 절편을 두지 않는다."""
    return Ridge(alpha=alpha, fit_intercept=False).fit(X, y).coef_


def fit_linear_fold(kind, Xtr, Xte, y_good_tr, y_reg_tr, gtr, feats, args, rng, k,
                    margin, record=None):
    """cv_scores 의 선형 가지. (평가분 점수, 전체 길이 가중치, 쓴 자리, 가중치)를 준다.

    kind 는 ('ridge', alpha) | ('topk', k, alpha) | ('dtopk', k, alpha) |
    ('rtopk', k, alpha, rep) | ('pairwise', C). record 를 주면 이 fold 에서 고른
    feature 이름을 담는다.

    k 는 fold 번호다. random top-k 의 난수씨앗에 들어가므로 받아야 한다."""
    cols = np.arange(len(feats))

    if kind[0] == "rtopk":
        # 2026-10-07 피드백: "랜덤으로 뽑아도 크게 다를 게 없다."
        # 선별이 실제로 값을 하는지 보려면 **무작위로 k개 뽑기**가 기준선으로
        # 있어야 한다. decorr이 이 분포의 위쪽 꼬리에 있어야 의미가 있다.
        rs = np.random.default_rng(args.seed + 7919 * kind[1] + 31 * kind[3] + k)
        cols = rs.choice(len(feats), size=min(kind[1], len(feats)),
                         replace=False)
        if record is not None:
            record.append([feats[c] for c in cols])

    if kind[0] in ("topk", "dtopk"):
        if kind[0] == "topk":
            # 값이 변하지 않는 타겟은 0으로 치고, 합을 학습 타겟 전체 수로
            # 나눈다. 그래야 타겟 하나에서만 변하는 feature가 우연히 높은
            # 상관을 얻어 뽑히는 일이 없다.
            r = within_corr(Xtr, y_good_tr, gtr)
            score = np.abs(np.nansum(r, axis=0) / r.shape[0])
            cols = np.argsort(-score, kind="stable")[:kind[1]]
        else:
            cols = select_decorrelated(Xtr, y_good_tr, gtr, kind[1],
                                       args.max_corr)
        if record is not None:
            record.append([feats[c] for c in cols])

    if kind[0] in ("ridge", "topk", "dtopk", "rtopk"):
        alpha = kind[1] if kind[0] == "ridge" else kind[2]
        yc = gtr.centre(y_reg_tr[:, None]).ravel()
        w = ridge_coef(Xtr[:, cols], yc, alpha)
    else:
        a, b = sample_pairs(gtr, y_good_tr, margin, args.pairs_per_target, rng)
        d = Xtr[a] - Xtr[b]
        lab = (y_good_tr[a] > y_good_tr[b]).astype(int)
        w = LogisticRegression(C=kind[1], fit_intercept=False,
                               max_iter=2000).fit(d, lab).coef_.ravel()
    full_w = np.zeros(len(feats))
    full_w[cols] = w
    return Xte[:, cols] @ w, full_w, cols, w
