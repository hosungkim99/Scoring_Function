#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""학습 손실 — Ranking + Regression (+ Listwise / Top-1 대리손실).

두 손실이 서로 다른 일을 합니다.

**Dynamic Margin Ranking** 은 **같은 타겟 안에서의 순서**를 맞춥니다. 우리가 실제로
평가받는 것이 "100개 중 어느 것을 1등으로 뽑았나"이므로 이게 주 손실입니다. margin 을
고정값이 아니라 `margin_scale x |rmsd_j - rmsd_i|` 로 두는 이유: 0.5Å 와 0.6Å 를
가르는 것과 0.5Å 와 8Å 를 가르는 것은 중요도가 다릅니다. 많이 다른 쌍은 많이 벌리고,
비슷한 쌍은 적게 벌립니다.

**Gaussian Decay Regression** 은 **절대 품질**을 붙잡습니다. 순위만 학습하면 "전부
나쁜데 그중 덜 나쁜 것"과 "전부 좋은데 그중 가장 좋은 것"을 구분할 근거가 없습니다.
목표값 `y = exp(-rmsd^2 / (2 sigma^2))` 는 sigma=2.0 에서 `exp(-rmsd^2/8)` 이 되어
0Å 에서 1, 2Å 에서 0.61, 4Å 에서 0.14 로 떨어집니다. **0~2Å 구간의 기울기가 가장
가파르므로** 정밀도가 필요한 곳에 학습 신호가 몰립니다.

**Listwise Softmax** 와 **Top-1 Success 대리손실** 은 앞의 두 항으로는 Top-1 이
기준선을 못 넘어서 더한 항입니다(val: rho 는 1위인데 Top-1 은 `cons_nn2_total` 과
동점). 쌍 손실은 margin 이 `|Δrmsd|` 에 비례해서 **1등을 가르는 쌍에 가장 약한
힘**이 걸립니다. 두 항은 타겟 안 포즈 전체를 한 번에 보고 맨 위를 직접 겨냥합니다.
**기본 가중치는 0** 이라, 켜지 않으면 기존 실험의 손실과 완전히 같습니다.

손실은 **반드시 타겟 안에서만** 계산합니다. 다른 타겟의 포즈와 점수를 비교하면
"쉬운 타겟 / 어려운 타겟"을 배우게 되고, 정작 필요한 타겟 내 변별력은 안 늘어납니다.
"""
import sys

sys.dont_write_bytecode = True

import torch
import torch.nn.functional as F


def gaussian_decay_target(sc_rmsd, sigma):
    """y = exp(-rmsd^2 / (2 sigma^2)). sigma=2.0 이면 exp(-rmsd^2/8)."""
    return torch.exp(-(sc_rmsd ** 2) / (2.0 * sigma ** 2))


def dynamic_margin_ranking_loss(scores, sc_rmsd, group, margin_scale, rmsd_cap=None):
    """같은 타겟 안의 모든 포즈 쌍에 대해 margin ranking 손실.

    rmsd 가 작은 쪽(i)이 큰 쪽(j)보다 `margin_scale * |rmsd_j - rmsd_i|` 만큼 높은
    점수를 받아야 합니다. 못 미친 만큼만 벌점입니다(hinge).

    **`rmsd_cap` 이 필요한 이유.** 이 데이터의 `sc_rmsd` 최댓값은 112Å 입니다. 상한이
    없으면 0.5Å 포즈와 100Å 포즈 사이의 margin 이 50 이 되는데, 그건 어떤 점수로도
    못 넘습니다. 그런 쌍이 손실과 기울기를 지배해서 **정작 중요한 0~2Å 구간의 미세한
    구분이 묻힙니다.** 회귀 항은 `exp(-r²/8)` 이라 8Å 넘으면 저절로 포화되는데 랭킹
    항만 포화가 없었습니다. 8Å 넘게 틀린 포즈들끼리는 "얼마나 더 틀렸는지"가 의미
    없으므로, 거리를 상한에서 자른 뒤 margin 을 계산합니다.
    """
    same_group = group.unsqueeze(0) == group.unsqueeze(1)
    better = sc_rmsd.unsqueeze(1) < sc_rmsd.unsqueeze(0)   # i 가 j 보다 좋다
    pairs = same_group & better
    if not pairs.any():
        return scores.sum() * 0.0                          # 그래프 연결은 유지
    i, j = pairs.nonzero(as_tuple=True)
    capped = sc_rmsd if not rmsd_cap else sc_rmsd.clamp(max=float(rmsd_cap))
    margin = margin_scale * (capped[j] - capped[i]).abs()
    return F.relu(margin - (scores[i] - scores[j])).mean()


def gaussian_decay_regression_loss(scores, sc_rmsd, sigma):
    """점수를 sigmoid 로 눌러 Gaussian decay 목표값과 맞춥니다.

    sigmoid 를 쓰는 이유: 목표값이 (0, 1] 범위인데 점수는 범위가 없습니다. sigmoid 는
    단조증가라 ranking 손실이 보는 순서를 바꾸지 않습니다.
    """
    return F.mse_loss(torch.sigmoid(scores), gaussian_decay_target(sc_rmsd, sigma))


def listwise_softmax_loss(scores, sc_rmsd, group, temperature=0.5, rmsd_cap=None):
    """타겟 안의 포즈 전체를 한 번에 보는 **listwise** 손실.

    쌍(pairwise) 손실의 한계가 측정으로 드러나서 넣습니다. margin 을 `|Δrmsd|` 에
    비례하게 두면 **정작 1등을 가르는 쌍의 margin 이 가장 작아집니다** — 0.8Å 와
    1.2Å 를 가르는 margin 은 0.2 뿐인데, 이미 맞히고 있는 쉬운 쌍(2Å 대 8Å)은
    margin 3.0 을 받습니다. 밀어주는 힘이 거꾸로 걸려 있는 셈입니다. val 에서
    그대로 보였습니다: 전체 순위 상관(rho 0.346)은 **모든 기준선보다 높은데**
    Top-1 은 `cons_nn2_total` 과 동점(0.00σ)이었습니다. **순서 전체는 잘 맞추면서
    맨 위를 못 집는 것**이 쌍 손실의 증상입니다.

    그래서 목표를 분포로 줍니다. `p_i = softmax(-rmsd_i / T)` 는 T 가 작으면 가장
    좋은 포즈에 확률을 거의 몰아줍니다(T=0.5 이면 1등 약 50%, 2등 약 34%). 예측
    분포 `q = softmax(s)` 와의 교차 엔트로피를 줄이면 **"가장 좋은 포즈의 점수를
    나머지 전부보다 높여라"가 직접 목적이 됩니다.**

    `temperature` 를 키우면 순위 전체를 고르게 맞추는 쪽(쌍 손실과 비슷해짐), 줄이면
    1등만 보는 쪽으로 갑니다. `rmsd_cap` 은 랭킹 항과 같은 이유로 씁니다.
    """
    capped = sc_rmsd if not rmsd_cap else sc_rmsd.clamp(max=float(rmsd_cap))
    total, counted = scores.sum() * 0.0, 0
    for g in torch.unique(group):
        member = group == g
        if int(member.sum()) < 2:
            continue
        r = capped[member]
        target = torch.softmax(-(r - r.min()) / temperature, dim=0)
        total = total - (target * torch.log_softmax(scores[member], dim=0)).sum()
        counted += 1
    return total / max(counted, 1)


def top1_success_surrogate_loss(scores, sc_rmsd, group, threshold=2.0):
    """**평가 지표를 그대로 미분 가능하게 쓴** 손실.

    우리가 받는 점수는 "1등으로 뽑은 포즈가 2Å 안인가"입니다. 그 안에서는 0.4Å 든
    1.9Å 든 똑같이 성공입니다. 그런데 기존 손실은 그 둘을 가르려고 힘을 씁니다 —
    지표가 신경 쓰지 않는 곳입니다.

    점수를 분포로 보면(`q = softmax(s)`) `sum_{i: rmsd_i < threshold} q_i` 가
    **"뽑은 포즈가 성공일 확률"** 바로 그것입니다. 그 로그를 최대화합니다.

    이 손실이 힘을 쓰는 곳이 정확합니다.
      - 합격 포즈가 하나도 없는 타겟(이 데이터의 약 11%, 상한이 0.889 인 이유):
        가르칠 것이 없으므로 **건너뜁니다.**
      - 포즈가 전부 합격인 타겟: `log(1) = 0` 이라 **저절로 기울기가 0** 입니다.
      - 합격이 일부뿐인 타겟: 신호가 여기로만 갑니다. **벌 수 있는 22.3%p 가
        정확히 이 타겟들에 있습니다.**

    `logsumexp` 로 더하는 이유: 합격 포즈가 여러 개일 때 그중 아무 하나에 확률을
    몰아주는 것도 정답입니다. 평균 로그(`mean(log q_i)`)로 쓰면 "합격 포즈 전부를
    동시에 1등으로 만들라"는 불가능한 요구가 되어 버립니다.
    """
    total, counted = scores.sum() * 0.0, 0
    for g in torch.unique(group):
        member = group == g
        accept = (sc_rmsd < threshold)[member]
        if not bool(accept.any()):
            continue                     # 풀 수 없는 타겟 — 가르칠 것이 없습니다
        logq = torch.log_softmax(scores[member], dim=0)
        total = total - torch.logsumexp(logq[accept], dim=0)
        counted += 1
    return total / max(counted, 1)


class HybridPoseLoss(torch.nn.Module):
    """Ranking + Regression (+ 선택적으로 Listwise / Top-1 대리손실) 결합.

    `listwise_weight` 와 `success_weight` 는 **기본값 0** 입니다. 기존 세 실험
    (gat_hybrid · gat_pure · egnn_hybrid)의 손실을 한 글자도 바꾸지 않기 위한
    것입니다 — 그래야 새 항의 효과만 따로 읽을 수 있습니다. 가중치가 0 이면 해당
    항은 **계산 자체를 건너뜁니다.**

    돌려주는 값에 각 항을 따로 담습니다. 첫 실행의 로그에서 항들의 **크기 비(比)**
    를 보고 가중치를 정하면 됩니다. 추정으로는 랭킹 약 2.5, listwise 약 2.8,
    success 약 0.4 이지만 실제 값을 보고 맞추는 것이 맞습니다.
    """

    def __init__(self, margin_scale=0.5, gaussian_sigma=2.0, reg_loss_weight=1.0,
                 rmsd_cap=8.0, listwise_weight=0.0, listwise_temperature=0.5,
                 success_weight=0.0, success_threshold=2.0):
        super().__init__()
        self.margin_scale = float(margin_scale)
        self.gaussian_sigma = float(gaussian_sigma)
        self.reg_loss_weight = float(reg_loss_weight)
        self.rmsd_cap = float(rmsd_cap) if rmsd_cap else None
        self.listwise_weight = float(listwise_weight)
        self.listwise_temperature = float(listwise_temperature)
        self.success_weight = float(success_weight)
        self.success_threshold = float(success_threshold)

    def forward(self, scores, sc_rmsd, group):
        zero = scores.sum() * 0.0          # 그래프 연결을 유지하는 0
        ranking = dynamic_margin_ranking_loss(scores, sc_rmsd, group, self.margin_scale,
                                              self.rmsd_cap)
        regression = gaussian_decay_regression_loss(scores, sc_rmsd, self.gaussian_sigma)
        total = ranking + self.reg_loss_weight * regression

        listwise = zero
        if self.listwise_weight:
            listwise = listwise_softmax_loss(scores, sc_rmsd, group,
                                             self.listwise_temperature, self.rmsd_cap)
            total = total + self.listwise_weight * listwise

        success = zero
        if self.success_weight:
            success = top1_success_surrogate_loss(scores, sc_rmsd, group,
                                                  self.success_threshold)
            total = total + self.success_weight * success

        return total, {'loss': float(total.detach()),
                       'loss_ranking': float(ranking.detach()),
                       'loss_regression': float(regression.detach()),
                       'loss_listwise': float(listwise.detach()),
                       'loss_success': float(success.detach())}


# ────────────────────────────────────────────────────────────────────────────
# 평가 지표 — 손실과 같은 파일에 두어 정의가 어긋나지 않게 합니다
# ────────────────────────────────────────────────────────────────────────────

def spearman(a, b):
    """두 벡터의 Spearman 상관계수(동점은 평균 순위)."""
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 2:
        return float('nan')

    def rank(v):
        order = np.argsort(v, kind='mergesort')
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(len(v), dtype=float)
        # 동점 처리: 같은 값끼리 평균 순위로 바꿉니다
        _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inverse, r)
        return (sums / counts)[inverse]

    ra, rb = rank(a), rank(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float('nan')
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def system_metrics(scores, sc_rmsd, topk=(1, 3, 5), thresholds=(2.0, 1.0)):
    """타겟 하나의 지표. 점수가 높을수록 좋은 포즈라고 봅니다.

    돌려주는 값에는 Top-k 성공 여부(임계값별), Top-1 의 실제 rmsd, Spearman 이 들어갑니다.
    Spearman 은 **점수와 rmsd 의 부호가 반대**이므로 음수가 좋습니다 — 보기 편하게
    부호를 뒤집어 `spearman`(클수록 좋음)으로 돌려줍니다.
    """
    import numpy as np
    scores = np.asarray(scores, dtype=float)
    sc_rmsd = np.asarray(sc_rmsd, dtype=float)
    order = np.argsort(-scores, kind='mergesort')     # 점수 내림차순
    ranked = sc_rmsd[order]
    out = {'n_poses': int(scores.size), 'top1_rmsd': float(ranked[0]),
           'best_possible_rmsd': float(sc_rmsd.min()),
           'spearman': -spearman(scores, sc_rmsd)}
    # **동점 처리가 지표를 부풀립니다.** 위의 argsort 는 안정 정렬이라 점수가 같으면
    # **배열에 먼저 있던 포즈가 항상 이깁니다.** 배열 순서는 split CSV 의 행 순서이고,
    # 그건 생산기/seed/sample 순서입니다. 즉 `cons_nn2_total` 처럼 정수 카운트인
    # 채점자는 맨 위에 동점이 수없이 깔린 채로 **"먼저 나온 생산기를 고른다"는
    # 숨은 사전지식**을 공짜로 얻습니다. 점수가 연속값인 우리 모델은 동점이 없어
    # 그 덕을 못 봅니다 — 비교가 기울어져 있었습니다.
    #
    # `top1_expected_*` 는 동점을 **균일 무작위로** 깼을 때의 기대 성공률입니다.
    # 표본을 뽑지 않고 정확히 계산합니다: 1위 동점 집합 안에서 합격 포즈의 비율.
    # 동점이 없으면(모델) `top1_success_*` 와 같은 값이라 손해가 없습니다.
    tied_top = scores == scores.max()
    out['top_tie_size'] = float(tied_top.sum())
    # **조기 종료·체크포인트 선택용 연속 지표.** Top-1 성공률은 타겟마다 0/1 이라
    # 427 타겟에서 최소 눈금이 0.23%p 인데, 같은 체크포인트를 두 번 채점해도
    # 타겟 4개(0.94%p)가 흔들립니다. **잡음이 눈금의 4배**라 개선을 감지할 수
    # 없고, 그 위에서 최댓값을 고르면 **사실상 무작위로 체크포인트를 뽑습니다.**
    # (실제로 best epoch 이 1·3·3·8 로 흩어졌습니다.)
    #
    # 여기서는 "고른 포즈가 얼마나 좋은가"를 연속값으로 봅니다. 회귀 항과 같은
    # 감쇠를 써서 0Å 에서 1, 2Å 에서 0.61, 4Å 에서 0.14 입니다 — **0~2Å 구간의
    # 기울기가 가장 가파르고**, 많이 틀린 포즈는 저절로 포화되어 이상치가
    # 평균을 흔들지 않습니다.
    #
    # 보고는 그대로 Top-1 성공률로 합니다. 이건 **고를 때만** 쓰는 지표입니다.
    out['top1_quality'] = float(gaussian_decay_target(
        torch.tensor(float(ranked[0])), 2.0))
    for t in thresholds:
        tag = f'{t:g}'.replace('.', 'p')
        out[f'top1_expected_{tag}'] = float((sc_rmsd[tied_top] < t).mean())
        for k in topk:
            out[f'top{k}_success_{tag}'] = float((ranked[:k] < t).any())
        out[f'has_near_native_{tag}'] = float((sc_rmsd < t).any())
        # 무작위로 하나 찍었을 때의 성공 확률 = 이 타겟에서 near-native 포즈의 비율.
        # 이걸 같이 내는 이유: 이 데이터는 포즈의 약 2/3 가 이미 2Å 안이라, Top-1
        # 성공률 0.63 같은 수를 기준선 없이 보면 좋은 건지 나쁜 건지 알 수 없습니다.
        out[f'random_top{min(topk)}_{tag}'] = float((sc_rmsd < t).mean())
    return out


def aggregate_metrics(rows, topk=(1, 3, 5), thresholds=(2.0, 1.0)):
    """타겟별 지표를 평균 냅니다. **타겟 단위 평균**이지 포즈 단위가 아닙니다.

    포즈 단위로 평균 내면 포즈가 많은 타겟이 더 큰 목소리를 냅니다. 우리가 재려는 것은
    "타겟 하나를 제대로 풀었나"이므로 타겟마다 한 표씩 줍니다.
    """
    import numpy as np
    if not rows:
        return {}
    out = {'n_systems': len(rows)}
    for t in thresholds:
        tag = f'{t:g}'.replace('.', 'p')
        for k in topk:
            key = f'top{k}_success_{tag}'
            out[key] = float(np.mean([r[key] for r in rows]))
        # 상한: near-native 를 가진 타겟 비율. 어떤 점수도 이걸 못 넘습니다.
        out[f'oracle_{tag}'] = float(np.mean([r[f'has_near_native_{tag}'] for r in rows]))
        # 하한: 무작위로 찍었을 때의 기대 성공률. 이걸 못 넘으면 모델이 쓸모없습니다.
        key = f'random_top{min(topk)}_{tag}'
        if key in rows[0]:
            out[f'random_{tag}'] = float(np.mean([r[key] for r in rows]))
    for t in thresholds:
        tag = f'{t:g}'.replace('.', 'p')
        key = f'top1_expected_{tag}'
        if key in rows[0]:
            out[key] = float(np.mean([r[key] for r in rows]))
    if 'top_tie_size' in rows[0]:
        # **평균만 내면 원인을 못 가립니다.** 평균 5.4 는 두 가지로 설명됩니다:
        #   (가) 타겟마다 포즈 5개쯤이 같은 점수 -> 점수 분해능 문제(bf16 등)
        #   (나) 타겟 95%는 동점이 없고 5%가 전부 동점 -> 그 타겟이 퇴화한 것
        # 둘은 고치는 방법이 완전히 다릅니다. 중앙값과 "동점이 있는 타겟 비율"을
        # 같이 내면 한 번에 갈립니다. (가)면 중앙값도 5 근처, (나)면 중앙값 1.0.
        sizes = np.array([r['top_tie_size'] for r in rows], dtype=float)
        out['top_tie_size'] = float(sizes.mean())
        out['top_tie_median'] = float(np.median(sizes))
        out['top_tie_share_gt1'] = float((sizes > 1).mean())
    if 'top1_quality' in rows[0]:
        out['top1_quality'] = float(np.mean([r['top1_quality'] for r in rows]))
    out['top1_mean_rmsd'] = float(np.mean([r['top1_rmsd'] for r in rows]))
    out['top1_median_rmsd'] = float(np.median([r['top1_rmsd'] for r in rows]))
    # 타겟 안에서 점수가 상수면 그 타겟의 rho 는 정의되지 않습니다(nan). 그런
    # 타겟을 빼고 평균을 내는 것은 맞지만, **몇 개에서 나온 값인지 같이 내지 않으면
    # 비교가 성립하지 않습니다.** 정수 카운트 열(`cons_n_atoms` 등)은 대부분의
    # 타겟에서 상수라 소수의 타겟만으로 계산된 rho 가 전체에서 계산된 rho 옆에
    # 나란히 서게 됩니다. 실제로 val 에서 `cons_n_atoms` 의 rho 가 0.370 으로
    # 우리 모델(0.348)보다 높아 보였는데 train rho 는 +0.000 이었습니다.
    finite = [r['spearman'] for r in rows if r['spearman'] == r['spearman']]
    out['spearman'] = float(np.mean(finite)) if finite else float('nan')
    out['spearman_n'] = len(finite)
    return out
