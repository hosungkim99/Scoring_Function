#!/usr/bin/env python3
"""등급·경계·Top-k 규칙. 여러 단계가 똑같이 써야 하는 정의만 모았습니다.

여기 있는 이름은 원래 30·31·32번 스크립트 안에 있었습니다. 뒤 번호가 그 값을 쓰려면
앞 번호를 통째로 불러와야 했고, 그래서 28번부터 45번까지 15단계 사슬이 생겼습니다.
사슬을 끊으려고 공유되는 정의만 이 파일로 옮겼습니다.
**코드는 한 줄도 바꾸지 않고 그대로 옮겼습니다.**

    30번에서  THRESHOLD · RELEVANCE_BINS · relevance_from_sc
    31번에서  BIN_SETS · near_native_level · parse_topk
    32번에서  HARD_CUT · HEADLINE_K

쓰는 쪽:
    _rules = _paths.load_src('rules')
    THRESHOLD = _rules.THRESHOLD
"""
import argparse


# 성공 기준. 평가에서만 쓰며 학습 등급과 혼동하지 않도록 따로 둡니다.
THRESHOLD = 2.0


# 학습용 등급 경계. (상한 A, 등급) 이며 그 외는 0입니다. 2.0A가 성공 기준과 일치하도록
# 경계에 포함시켜, 등급 3 이상이 곧 near-native가 되게 맞췄습니다.
RELEVANCE_BINS = ((1.0, 4), (2.0, 3), (3.0, 2), (5.0, 1))


def relevance_from_sc(sc, scheme):
    """sc_rmsd -> 학습용 등급. 평가 기준(2A 이진)은 이 함수와 무관합니다.

    경계가 겹치지 않도록 느슨한 경계부터 덮어씁니다. sc_rmsd가 결측인 pose는 0이 되지만,
    그런 pose는 label_known이 False라 학습에 들어가지 않습니다.
    """
    import numpy as np
    rel = np.zeros(sc.shape, dtype=np.int8)
    if scheme == 'binary':
        rel[sc < THRESHOLD] = 1
        return rel
    for cut, level in sorted(RELEVANCE_BINS, reverse=True):
        rel[sc < cut] = level
    return rel


# 등급 경계. default는 30번과 동일, asymmetric은 2A 경계 간격을 벌려 우선순위를 복원합니다
# (11 vs 10 = 10% 차이, 10 vs 2 = 5배). 둘 다 2A 컷의 등급 이상 == near_native 입니다.
BIN_SETS = {
    'default': ((1.0, 4), (2.0, 3), (3.0, 2), (5.0, 1)),
    'asymmetric': ((1.0, 11), (2.0, 10), (3.0, 2), (5.0, 1)),
}


def near_native_level(bins, scheme):
    """near_native(sc<2A)에 해당하는 최소 등급. 동치성 검증에 씁니다."""
    if scheme == 'binary':
        return 1
    return dict((c, l) for c, l in bins)[THRESHOLD]


def parse_topk(text):
    """'1,3,5' -> (1, 3, 5). 중복·비정수는 거부합니다."""
    values = []
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit() or int(part) < 1:
            raise argparse.ArgumentTypeError(f'topk는 1 이상의 정수여야 합니다: {part}')
        values.append(int(part))
    if not values or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError('topk가 비었거나 중복입니다.')
    return tuple(sorted(values))


# 어려운 층 = 무작위 Top-5 성공확률 0.5 미만(§10 전반에서 쓴 정의).
HARD_CUT = 0.5


# 기준 칸. 허용폭은 실행 중에 시드 간 표준편차로 측정하며, 아래 값은 반복이 1회일
# 때나 표준편차가 비정상적으로 작게 나올 때만 쓰는 하한입니다.
HEADLINE_K = 5
