#!/usr/bin/env python3
"""평가 규칙과 통계 — 공통 모듈.

동점 처리, 선택 규칙의 순서, 성공 여부, lift, 짝지은 비교의 표준오차.
28·31·32·39 에 흩어져 있었고 판정의 분모가 되는 수를 내는 자리입니다.

이 파일의 함수와 상수는 원래 파이프라인 스크립트 안에 있던 것을 **소스 줄 그대로**
옮긴 것입니다. 한 글자도 다시 쓰지 않았습니다. 원래 자리에는 같은 이름의 호환
별칭이 남아 있어 부르는 쪽 코드는 바뀌지 않았습니다.

옮겨온 곳:
    RULE_B_MAX             <- 31_combined_model.py
    RULES                  <- 31_combined_model.py
    HEADLINE_RULE          <- 32_feature_selection.py
    tie_key                <- 28_baseline_model.py
    normalized_lift        <- 28_baseline_model.py
    rule_order             <- 31_combined_model.py
    hits_from_order        <- 32_feature_selection.py
    mean_se                <- 39_baseline_contrast.py
    mcnemar_exact          <- 39_baseline_contrast.py
    rate_block             <- 39_baseline_contrast.py

common 은 파이프라인 스크립트를 부르지 않습니다(순환 방지).
"""
import hashlib
import math
import types


RULE_B_MAX = 2

RULES = ('plain', 'ruleA', 'ruleB')

HEADLINE_RULE = 'ruleA'

def tie_key(pose_id):
    """동점을 결정적으로 깨되 생성 모델과 무관한 해시 키(B① 명세)."""
    return int(hashlib.sha1(str(pose_id).encode()).hexdigest(), 16)


def normalized_lift(model_rate, random_rate):
    """남아 있던 여백 중 몇 %를 잡았는가. 층마다 천장이 달라 raw lift로는 비교가 안 됩니다."""
    room = 1.0 - random_rate
    if room <= 1e-9:
        return None
    return (model_rate - random_rate) / room


def rule_order(generators, mode, kmax):
    """점수 내림차순 정렬 상태의 생성기 배열에서 고를 위치를 순서대로 돌려줍니다.

    모든 규칙이 접두사 성질을 가지므로 kmax까지 한 번 만들고 k별로 앞에서 잘라 씁니다.
      plain : 점수 상위 그대로
      ruleA : 생성기별 1위를 먼저, 남은 자리는 점수순
      ruleB : 점수순이되 생성기당 최대 RULE_B_MAX개
    """
    n = len(generators)
    if mode == 'plain':
        return list(range(min(kmax, n)))
    if mode == 'ruleA':
        seen, first, rest = set(), [], []
        for i, gen in enumerate(generators):
            if gen in seen:
                rest.append(i)
            else:
                seen.add(gen)
                first.append(i)
        return (first + rest)[:kmax]
    count, picked = {}, []
    for i, gen in enumerate(generators):
        if count.get(gen, 0) < RULE_B_MAX:
            picked.append(i)
            count[gen] = count.get(gen, 0) + 1
            if len(picked) == kmax:
                break
    if len(picked) < kmax:
        # 생성기 수 x 상한이 kmax보다 작으면 점수순으로 채웁니다.
        taken = set(picked)
        picked += [i for i in range(n) if i not in taken][:kmax - len(picked)]
    return picked


def hits_from_order(group, order, topk, kmax):
    """한 정렬에서 규칙별·k별 성공 여부."""
    out = {}
    for rule in RULES:
        idx = combined.rule_order(group['gen'][order], rule, kmax)
        sel = order[idx]
        for k in topk:
            out[(rule, k)] = bool(group['nn'][sel[:k]].any())
    return out


def mean_se(values):
    """표본 평균과 평균의 표준오차. 시스템 단위 벡터에 씁니다."""
    import numpy as np
    arr = np.asarray(values, dtype='float64')
    n = arr.size
    if n < 2:
        return (float(arr.mean()) if n else None), None
    return float(arr.mean()), float(arr.std(ddof=1) / math.sqrt(n))


def mcnemar_exact(b, c):
    """짝지은 이항 정확검정. b = 대조군만 성공, c = 모델만 성공.

    두 방법이 같다면 b+c 개의 불일치가 각각 반반으로 갈려야 합니다.
    양측 p 는 min(b,c) 이하가 나올 확률의 2배입니다(1 로 자릅니다).
    """
    n = int(b) + int(c)
    if n == 0:
        return {'b': int(b), 'c': int(c), 'n_discordant': 0, 'p_value': 1.0,
                'note': '불일치가 없습니다. 두 방법이 모든 시스템에서 같습니다.'}
    lo = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(lo + 1)) * (0.5 ** n)
    p = min(1.0, 2.0 * tail)
    return {'b': int(b), 'c': int(c), 'n_discordant': n,
            'p_value': round(float(p), 6),
            'note': 'b 가 크면 대조군이, c 가 크면 모델이 낫습니다.'}


def rate_block(groups, hits, rand_vec, k, rule=HEADLINE_RULE):
    """성공률·lift·lift 의 표준오차를 한 번에. SE 는 시스템 단위 차이에서 냅니다."""
    import numpy as np
    hit = hits[(rule, k)].astype('float64')
    diff = hit - rand_vec
    rate, _ = mean_se(hit)
    lift, lift_se = mean_se(diff)
    return {'rate': round(float(rate), 4),
            'lift': round(float(lift), 4),
            'lift_se': (round(float(lift_se), 5) if lift_se is not None else None),
            'hits': int(hits[(rule, k)].sum()),
            'systems': int(hit.size)}


# 32번의 hits_from_order 는 combined.rule_order 를 부릅니다. combined 는
# 곧 31번이고, 31번의 rule_order 가 위에 있습니다.
combined = types.SimpleNamespace(rule_order=rule_order)
