#!/usr/bin/env python3
"""
후보 순위 매기기(MQA / EMA)에 쓰는 합의도 feature.

parse_candidates.py가 만든 표를 읽어 후보마다 CA(와 리간드) 좌표를 적재하고,
타겟별로 모든 후보 쌍의 유사도 행렬을 계산한 뒤, 후보별 합의도 feature로
요약한다.

같은 모델 안에서의 합의와 모델 간 합의를 처음부터 끝까지 **분리해서** 다룬다.
한 생성 모델이 seed를 바꿔도 같은 실수를 반복하는 것이 합의로 둔갑하면 안 되기
때문이다.

지표
----
rmsd_ca   공통 CA 원자에 대한 가중치 없는 Kabsch 중첩 RMSD
tm        주어진 1:1 잔기 대응에 대한 TM-score. 표준적인 seed-and-refine 반복
          방식을 쓴다(--tm-seeds / --tm-iters 참고). TM-align이 아니라
          TM-score다. 한 타겟의 후보들은 잔기 집합이 동일하므로 서열 정렬을
          따로 찾지 않는다. 추정값이며, 참조 구현인 TMscore 실행 파일과 조금
          다를 수 있다.
gdt_ts    TM이 최적인 중첩에서 계산
lddt_ca   중첩 없이 계산하는 CA lDDT (--lddt 를 줄 때만)
lig_rmsd  단백질을 중첩한 뒤의 리간드 RMSD. 대칭 보정 없이 번호끼리 맞춘다.
          전역 중첩 기준과 주머니 중첩 기준 두 가지를 낸다
lig_scrmsd SC-RMSD. 위와 같되 리간드 분자 그래프의 자기동형 전체에 대해
          최솟값을 취한다. 등가인 인산기 산소, 카복실기, 고리 뒤집힘이 해결된다.
          자세의 일치를 볼 때 써야 하는 값이다
lig_cdist 같은 중첩에서의 리간드 무게중심 거리

사용법
------
    python pipeline/2_consensus.py --candidates full/cand/<타겟>.csv \
        -o full/cons/<타겟>.csv --lddt --report full/cons/<타겟>.report.json
    python pipeline/2_consensus.py --candidates <후보 CSV> -o /dev/null --benchmark
"""

from __future__ import annotations

import argparse
import importlib.util
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

def _load(mod_name, file_name):
    """단계 번호로 시작하는 파일은 `import 1_...`이 문법 오류라 그냥 가져올 수
    없다. 파일 경로로 직접 읽어 모듈로 만든다. sys.modules에 넣어 두므로 같은
    파일을 두 번 읽지 않는다."""
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(
        mod_name, Path(__file__).resolve().parent / file_name)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod

read_atom_site = _load("parse_candidates", "1_parse_candidates.py").read_atom_site


# --------------------------------------------------------------------------
# 좌표 추출
# --------------------------------------------------------------------------

def load_coords(cif_path):
    """CA 잔기 키와 좌표, 리간드 원소 목록과 좌표를 돌려준다."""
    cols, rows = read_atom_site(Path(cif_path))
    if not cols:
        return None
    idx = {c: i for i, c in enumerate(cols)}

    def get(row, name):
        j = idx.get(name)
        return row[j] if j is not None else ""

    ca_keys, ca_xyz = [], []
    lig_elems, lig_xyz = [], []
    for row in rows:
        xyz = (float(get(row, "Cartn_x")), float(get(row, "Cartn_y")),
               float(get(row, "Cartn_z")))
        if get(row, "group_PDB") == "ATOM":
            if get(row, "label_atom_id") == "CA":
                chain = get(row, "auth_asym_id") or get(row, "label_asym_id")
                ca_keys.append((chain, get(row, "auth_seq_id")))
                ca_xyz.append(xyz)
        else:
            # 원소 기호를 대문자로 통일한다. 두 글자 원소의 대소문자를 생성
            # 모델마다 다르게 쓰는데(af3는 "Cl", 나머지는 "CL"), 대소문자를
            # 구분해 비교하면 같은 리간드를 서로 다른 것으로 잘못 판정하게
            # 된다
            lig_elems.append(get(row, "type_symbol").upper())
            lig_xyz.append(xyz)

    return {
        "ca_keys": ca_keys,
        "ca_xyz": np.asarray(ca_xyz, dtype=np.float64),
        "lig_elems": lig_elems,
        "lig_xyz": np.asarray(lig_xyz, dtype=np.float64) if lig_xyz
        else np.zeros((0, 3)),
    }


# --------------------------------------------------------------------------
# 묶음 단위 중첩과 지표 계산
# --------------------------------------------------------------------------

def kabsch_batch(A, B, w=None):
    """A를 B에 중첩한다. A, B는 (P, N, 3). 원자별 가중치 w (P, N)는 선택.

    (회전된 A, R, A의 무게중심, B의 무게중심)을 돌려준다. 같은 변환을 다른
    원자(예: 리간드)에 그대로 적용할 수 있게 하기 위해서다.
    """
    if w is None:
        w = np.ones(A.shape[:2], dtype=A.dtype)
    wc = w[..., None]
    wsum = wc.sum(axis=1, keepdims=True)
    ca = (wc * A).sum(axis=1, keepdims=True) / wsum
    cb = (wc * B).sum(axis=1, keepdims=True) / wsum
    Ac, Bc = A - ca, B - cb

    H = np.einsum("pni,pnj->pij", Ac * wc, Bc)
    U, _, Vt = np.linalg.svd(H)
    V = Vt.transpose(0, 2, 1)
    Ut = U.transpose(0, 2, 1)
    d = np.sign(np.linalg.det(np.matmul(V, Ut)))
    D = np.zeros_like(H)
    D[:, 0, 0] = 1.0
    D[:, 1, 1] = 1.0
    D[:, 2, 2] = d
    R = np.matmul(np.matmul(V, D), Ut)
    return np.matmul(Ac, R.transpose(0, 2, 1)) + cb, R, ca, cb


def apply_transform(X, R, ca, cb):
    """kabsch_batch가 돌려준 변환을 다른 원자 X (P, K, 3)에 적용한다."""
    if X.shape[1] == 0:
        return X
    return np.matmul(X - ca, R.transpose(0, 2, 1)) + cb


def tm_d0(length):
    if length <= 15:
        return 0.5
    return max(0.5, 1.24 * (length - 15) ** (1.0 / 3.0) - 1.8)


def tm_score_batch(A, B, d0, n_iter=10, n_seeds=3, min_keep=4):
    """1:1 대응이 고정된 쌍들에 대한 TM-score.

    표준 seed-and-refine 방식이다. 잔기 구간 하나에서 시작해 중첩하고, 기준
    거리 안의 잔기만 남겨 다시 중첩하기를 반복한다. 여러 시작점을 시도해 쌍마다
    가장 좋은 TM을 남긴다.

    (tm, best_d2)를 돌려준다. best_d2 (P, N)는 가장 좋은 TM이 나온 중첩에서의
    제곱 편차이고, GDT-TS 계산에 다시 쓴다.
    """
    P, N, _ = A.shape
    d0sq = d0 * d0
    best_tm = np.zeros(P)
    best_d2 = np.full((P, N), np.inf)

    windows = [(0, N)]
    for frac in (2, 4):
        wlen = max(min_keep, N // frac)
        if wlen >= N:
            continue
        for start in (0, N - wlen):
            windows.append((start, start + wlen))
    windows = windows[:max(1, n_seeds)]

    dcut = d0 + 1.0
    keep_min = max(min_keep, N // 10)

    for (s, e) in windows:
        w = np.zeros((P, N), dtype=A.dtype)
        w[:, s:e] = 1.0
        prev = None
        for _ in range(n_iter):
            Arot, _, _, _ = kabsch_batch(A, B, w)
            d2 = ((Arot - B) ** 2).sum(axis=-1)
            tm = (1.0 / (1.0 + d2 / d0sq)).sum(axis=1) / N

            better = tm > best_tm
            if better.any():
                best_tm = np.where(better, tm, best_tm)
                best_d2[better] = d2[better]

            # 기준 거리 안의 잔기를 남기되, keep_min 개보다 적어지지는 않게 한다
            kth = np.partition(d2, keep_min - 1, axis=1)[:, keep_min - 1]
            thr = np.maximum(dcut * dcut, kth)[:, None]
            w = (d2 <= thr).astype(A.dtype)
            if prev is not None and np.array_equal(w, prev):
                break
            prev = w
    return best_tm, best_d2


def gdt_ts_from_d2(d2):
    d = np.sqrt(d2)
    return sum((d < c).mean(axis=1) for c in (1.0, 2.0, 4.0, 8.0)) / 4.0


def lddt_ca_batch(Dref, Dmod, mask, thresholds=(0.5, 1.0, 2.0, 4.0)):
    """중첩 없이 계산하는 CA lDDT. 쌍 묶음 단위로 처리한다.

    Dref, Dmod는 (P, N, N) 거리 행렬. mask는 기준 구조에서 포함 반경 안에 드는
    쌍을 나타내는 (P, N, N) 불리언.
    """
    diff = np.abs(Dref - Dmod)
    n = mask.sum(axis=(1, 2)).astype(np.float64)
    n[n == 0] = np.nan
    score = sum(((diff < t) & mask).sum(axis=(1, 2)) / n for t in thresholds)
    return score / len(thresholds)


# --------------------------------------------------------------------------
# 대칭 보정 리간드 RMSD (SC-RMSD)
#
#
# SC-RMSD는 리간드 분자 그래프의 자기동형(automorphism) 전체에 대해 구한
# 보통 RMSD의 최솟값이다. 도킹 평가의 표준 정의다(spyrmsd, PoseBusters).
# 그래프는 원소 표지와 연결만 담고 결합 차수는 **일부러** 무시한다. 그래야
# 공명으로 등가인 원자들 -- 인산기 말단 산소 세 개, 카복실기 산소, 고리
# 뒤집힘 -- 이 서로 바꿔도 같은 것으로 처리되며, 보정의 목적이 정확히
# 그것이다.
#
# 리간드를 자기 자신에 다시 중첩하지 **않는다.** 단백질 좌표계를 유지하므로,
# 이 값은 형태의 유사도가 아니라 자세의 일치도를 잰다.

COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "NA": 1.66, "MG": 1.41, "SI": 1.11, "P": 1.07, "S": 1.05, "CL": 1.02,
    "K": 2.03, "CA": 1.76, "MN": 1.61, "FE": 1.52, "CO": 1.50, "NI": 1.24,
    "CU": 1.32, "ZN": 1.22, "AS": 1.19, "SE": 1.20, "BR": 1.20, "I": 1.39,
}
DEFAULT_RADIUS = 1.20


def perceive_bonds(elems, coord_stack, tol=0.45, min_frac=0.5):
    """원자 간 거리로 만든 인접 행렬.

    모든 후보에서 결합을 추론하고, 그중 `min_frac` 이상에서 나타난 결합만
    남긴다. 뒤틀린 후보 하나가 타겟 전체의 기준 그래프를 바꾸지 못하게 하려는
    것이다.
    """
    k = len(elems)
    radii = np.array([COVALENT_RADII.get(e.upper(), DEFAULT_RADIUS) for e in elems])
    cut = radii[:, None] + radii[None, :] + tol
    votes = np.zeros((k, k), dtype=int)
    for xyz in coord_stack:
        d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        votes += ((d < cut) & ~np.eye(k, dtype=bool)).astype(int)
    return votes >= max(1, int(math.ceil(min_frac * len(coord_stack))))


def _refine_colours_joint(graphs, max_rounds=30):
    """여러 그래프를 한꺼번에 처리하는 1-WL 색 정련.

    함께 정련하는 것이 중요하다. 색의 알파벳이 공유되어야 하며, 그러지 않으면
    서로 다른 그래프에서 나온 색을 맞대어 비교할 수 없다.
    """
    colours = [[hash(e.upper()) for e in elems] for elems, _ in graphs]
    for _ in range(max_rounds):
        sigs = []
        for (elems, adj), col in zip(graphs, colours):
            sigs.append([(col[i], tuple(sorted(col[j]
                                               for j in np.nonzero(adj[i])[0])))
                         for i in range(len(elems))])
        uniq = {s: n for n, s in enumerate(
            sorted({s for sig in sigs for s in sig}, key=repr))}
        new = [[uniq[s] for s in sig] for sig in sigs]
        if new == colours:
            break
        colours = new
    return colours


def graph_isomorphisms(elems_a, adj_a, elems_b, adj_b, limit=100000):
    """그래프 A에서 B로 가는 모든 동형사상을 번호 대응표로 돌려준다.

    maps[m][i] = A의 원자 i가 대응되는 B의 번호. A == B이면 자기동형군이 되고,
    같은 분자를 원자 순서만 다르게 적은 두 경우 -- 예를 들어 CCD 순서로 적힌
    PDB 리간드와 SMILES 순서로 적힌 예측 -- 에는 둘을 비교하기 위해 반드시
    필요한 대응이 된다.

    (maps, 잘림 여부)를 돌려준다. 두 그래프가 동형이 아니면 maps는 빈 목록이다.
    """
    ka, kb = len(elems_a), len(elems_b)
    if ka == 0 and kb == 0:
        return np.zeros((1, 0), dtype=int), False
    if ka != kb:
        return np.zeros((0, ka), dtype=int), False

    col_a, col_b = _refine_colours_joint([(elems_a, adj_a), (elems_b, adj_b)])
    if Counter(col_a) != Counter(col_b):
        return np.zeros((0, ka), dtype=int), False

    by_colour_b = defaultdict(list)
    for i, c in enumerate(col_b):
        by_colour_b[c].append(i)

    # 제약이 가장 많은 원자부터 대응시키고, 새로 대응되는 원자가 이미 대응된
    # 원자와 이웃하도록 해서 틀린 부분 대응을 일찍 걸러낸다
    order, placed = [], set()
    remaining = sorted(range(ka), key=lambda i: (len(by_colour_b[col_a[i]]),
                                                 -int(adj_a[i].sum())))
    while remaining:
        nxt = None
        for i in remaining:
            if any(j in placed for j in np.nonzero(adj_a[i])[0]):
                nxt = i
                break
        if nxt is None:
            nxt = remaining[0]
        order.append(nxt)
        placed.add(nxt)
        remaining.remove(nxt)

    adj_lists_a = [np.nonzero(adj_a[i])[0] for i in range(ka)]
    maps, truncated = [], False
    mapping = [-1] * ka
    used = [False] * kb

    def backtrack(depth):
        nonlocal truncated
        if truncated:
            return
        if depth == ka:
            maps.append(list(mapping))
            if len(maps) >= limit:
                truncated = True
            return
        src = order[depth]
        for dst in by_colour_b[col_a[src]]:
            if used[dst]:
                continue
            ok = True
            for nb in adj_lists_a[src]:
                if mapping[nb] != -1 and adj_b[dst][mapping[nb]] == 0:
                    ok = False
                    break
            if ok:
                mapping[src] = dst
                used[dst] = True
                backtrack(depth + 1)
                used[dst] = False
                mapping[src] = -1
            if truncated:
                return

    backtrack(0)
    return np.asarray(maps, dtype=int).reshape(len(maps), ka), truncated


def graph_automorphisms(elems, adj, limit=100000):
    """원소 표지가 붙은 그래프의 모든 자기동형을 번호 순열로 돌려준다.

    (perms, 잘림 여부)를 돌려준다. perms[0]은 언제나 항등 순열이다.
    """
    k = len(elems)
    if k == 0:
        return np.zeros((1, 0), dtype=int), False

    arr, truncated = graph_isomorphisms(elems, adj, elems, adj, limit=limit)
    if arr.shape[0] == 0:
        arr = np.arange(k, dtype=int).reshape(1, k)
    # 재현성을 위해 항등 순열을 맨 앞에 둔다
    ident = np.arange(k)
    hit = np.where((arr == ident).all(axis=1))[0]
    if hit.size and hit[0] != 0:
        arr[[0, hit[0]]] = arr[[hit[0], 0]]
    return arr, truncated


def sc_rmsd_batch(A, B, perms):
    """자기동형 전체에 대한 RMSD(A[perm], B)의 최솟값. A, B는 (P, K, 3)."""
    if A.shape[1] == 0:
        return np.zeros(A.shape[0])
    best = None
    for p in perms:
        r = np.sqrt(((A[:, p, :] - B) ** 2).sum(axis=-1).mean(axis=1))
        best = r if best is None else np.minimum(best, r)
    return best


def rdkit_automorphism_count(elems, coords):
    """자기동형 개수를 RDKit으로 독립적으로 대조한다.

    (개수, 비고)를 돌려준다. RDKit은 선택 사항이며, 없어도 오류가 아니다.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds
    except Exception as exc:  # pragma: no cover - optional dependency
        return None, "rdkit unavailable (%s)" % exc
    try:
        mol = Chem.RWMol()
        conf_pos = []
        for e, xyz in zip(elems, coords):
            mol.AddAtom(Chem.Atom(e.capitalize()))
            conf_pos.append(xyz)
        m = mol.GetMol()
        conf = Chem.Conformer(m.GetNumAtoms())
        for i, xyz in enumerate(conf_pos):
            conf.SetAtomPosition(i, [float(v) for v in xyz])
        m.AddConformer(conf)
        rdDetermineBonds.DetermineConnectivity(m)
        Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ADJUSTHS |
                         Chem.SanitizeFlags.SANITIZE_SETAROMATICITY,
                         catchErrors=True)
        matches = m.GetSubstructMatches(m, uniquify=False, useChirality=False,
                                        maxMatches=100000)
        return len(matches), "rdkit connectivity-only"
    except Exception as exc:  # pragma: no cover
        return None, "rdkit failed (%s)" % exc


# --------------------------------------------------------------------------
# 군집화 (평균 연결법. scipy 없이 구현)
# --------------------------------------------------------------------------

def average_linkage(dist, threshold):
    """평균 연결 병합 군집화. 최소 거리가 t 이하인 동안 계속 합친다.

    군집 번호 배열을 돌려준다. dist는 대칭 정사각 행렬이다.
    """
    n = dist.shape[0]
    clusters = {i: [i] for i in range(n)}
    d = dist.astype(np.float64).copy()
    np.fill_diagonal(d, np.inf)
    active = list(range(n))

    while len(active) > 1:
        sub = d[np.ix_(active, active)]
        k = int(np.argmin(sub))
        i, j = divmod(k, len(active))
        if sub[i, j] > threshold:
            break
        ai, aj = active[i], active[j]
        ni, nj = len(clusters[ai]), len(clusters[aj])
        for a in active:
            if a in (ai, aj):
                continue
            merged = (d[ai, a] * ni + d[aj, a] * nj) / (ni + nj)
            d[ai, a] = d[a, ai] = merged
        clusters[ai].extend(clusters[aj])
        del clusters[aj]
        active.remove(aj)

    labels = np.zeros(n, dtype=int)
    for new_id, (_, members) in enumerate(
            sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))):
        for m in members:
            labels[m] = new_id
    return labels


# --------------------------------------------------------------------------
# 타겟 단위 합의도
# --------------------------------------------------------------------------

def _masked_mean(vals, mask):
    sel = vals[mask]
    return float(sel.mean()) if sel.size else float("nan")


# 각 블록이 내보내는 컬럼 접미사를 쓰는 순서대로 적어 둔다. 모듈 상수로
# 두는 이유는, 계산하지 못한 블록도 같은 컬럼을 빈 값으로 낼 수 있게
# 하기 위해서다. 그러지 않으면 타겟마다 CSV 스키마가 달라지고, 이어붙일
# 때 모든 값이 한 칸씩 밀린다.
AGG_SUFFIXES = ("_mean_all", "_median_all", "_std_all", "_mean_within_model",
                "_mean_cross_model", "_mean_same_seed",
                "_mean_within_model_diff_seed", "_within_minus_cross",
                "_best", "_nn_model", "_nn_same_model")
CLUSTER_SUFFIXES = ("_id", "_size", "_frac", "_n_models", "_model_counts")

# contact-lDDT는 요약을 4개만 쓴다. 기존 합의도가 9지표 x 11요약으로 97개까지
# 불어난 전례가 있어 조합으로 부풀리지 않기로 했고(원칙 3), 도구별 축
# (_within_model / _cross_model)은 "어느 도구가 몇 개 만들었나"에 의존하므로
# 넣지 않는다(A4).
CONTACT_SUFFIXES = ("_mean_all", "_median_all", "_std_all", "_best")


def aggregate_slim(mat, higher_is_better, prefix, out_rows):
    """요약 4개짜리 집계. 도구별 축 없이 전체 분포와 최선값만 낸다."""
    n = mat.shape[0]
    for i in range(n):
        others = np.ones(n, dtype=bool)
        others[i] = False
        row, v = out_rows[i], mat[i]
        if not others.any():            # 후보가 하나뿐. 스키마만 맞춘다
            for suf in CONTACT_SUFFIXES:
                row[prefix + suf] = float("nan")
            continue
        row[prefix + "_mean_all"] = _masked_mean(v, others)
        row[prefix + "_median_all"] = float(np.median(v[others]))
        row[prefix + "_std_all"] = float(v[others].std())
        row[prefix + "_best"] = float(v[others].max() if higher_is_better
                                      else v[others].min())


def aggregate(mat, models, seeds, higher_is_better, prefix, out_rows):
    """모든 쌍의 행렬을 후보별 합의도 컬럼으로 요약한다."""
    n = mat.shape[0]
    models = np.asarray(models)
    seeds = np.asarray(seeds)

    for i in range(n):
        others = np.ones(n, dtype=bool)
        others[i] = False
        same_model = (models == models[i]) & others
        cross_model = (models != models[i]) & others
        same_seed = same_model & (seeds == seeds[i])
        diff_seed = same_model & (seeds != seeds[i])

        row = out_rows[i]
        v = mat[i]
        row[prefix + "_mean_all"] = _masked_mean(v, others)
        row[prefix + "_median_all"] = (
            float(np.median(v[others])) if others.any() else float("nan"))
        row[prefix + "_std_all"] = (
            float(v[others].std()) if others.any() else float("nan"))
        row[prefix + "_mean_within_model"] = _masked_mean(v, same_model)
        row[prefix + "_mean_cross_model"] = _masked_mean(v, cross_model)
        row[prefix + "_mean_same_seed"] = _masked_mean(v, same_seed)
        row[prefix + "_mean_within_model_diff_seed"] = _masked_mean(v, diff_seed)

        # 자기 모델끼리 동의하는 정도와 다른 모델들과 동의하는 정도의 차이.
        # 차이가 크면 그 모델만의 고유한 버릇이라는 뜻이다
        wm, cm = row[prefix + "_mean_within_model"], row[prefix + "_mean_cross_model"]
        row[prefix + "_within_minus_cross"] = (
            wm - cm if not (math.isnan(wm) or math.isnan(cm)) else float("nan"))

        if others.any():
            cand = np.where(others)[0]
            best = cand[np.argmax(v[cand])] if higher_is_better \
                else cand[np.argmin(v[cand])]
            row[prefix + "_best"] = float(v[best])
            row[prefix + "_nn_model"] = str(models[best])
            row[prefix + "_nn_same_model"] = bool(models[best] == models[i])
        else:                                   # 후보가 하나뿐인 경우. 스키마만 맞춰 내보낸다
            row[prefix + "_best"] = float("nan")
            row[prefix + "_nn_model"] = ""
            row[prefix + "_nn_same_model"] = ""


def consensus_for_target(target_id, cands, args, report):
    """타겟 하나의 후보 집합에 대해 모든 합의도 feature를 계산한다."""
    t0 = time.time()
    n = len(cands)
    coords = [c["coords"] for c in cands]
    # 배포용 빠른 모드. 최종 모델이 쓰는 feature에 단백질 합의도가 없으므로
    # TM·GDT·lDDT와 단백질 군집을 건너뛴다. 컬럼은 그대로 두고 빈 값을 넣어
    # 스키마를 유지한다(빠진 컬럼이 있으면 이어붙일 때 값이 밀린다).
    lig_only = getattr(args, "ligand_only", False)

    # ---- 이 타겟의 모든 후보가 공통으로 가진 CA 잔기 집합 ----
    common = set(coords[0]["ca_keys"])
    for c in coords[1:]:
        common &= set(c["ca_keys"])
    common_sorted = [k for k in coords[0]["ca_keys"] if k in common]
    n_common = len(common_sorted)
    if n_common < 4:
        report["errors"].append("%s: only %d common CA residues" % (target_id, n_common))
        return []

    pos = {k: i for i, k in enumerate(common_sorted)}
    X = np.zeros((n, n_common, 3))
    for m, c in enumerate(coords):
        for k, xyz in zip(c["ca_keys"], c["ca_xyz"]):
            j = pos.get(k)
            if j is not None:
                X[m, j] = xyz

    max_res = max(len(c["ca_keys"]) for c in coords)
    residues_dropped = max_res - n_common

    # ---- 리간드 원자 대응: 모든 후보가 같은 원소를 같은 순서로 적었을 때만
    #      번호끼리 맞추는 방식이 유효하다 ----
    n_lig = len(coords[0]["lig_elems"])
    counts = {len(c["lig_elems"]) for c in coords}
    if n_lig == 0:
        lig_ok, skip = False, "no_ligand_atoms"
    elif len(counts) > 1:
        lig_ok, skip = False, "atom_count_mismatch"
    elif any(c["lig_elems"] != coords[0]["lig_elems"] for c in coords):
        lig_ok, skip = False, "atom_order_mismatch"
    else:
        lig_ok, skip = True, ""
    L = np.stack([c["lig_xyz"] for c in coords]) if lig_ok else None

    # ---- 대칭 보정 RMSD에 쓸 리간드 그래프 자기동형 ----
    perms, aut_truncated, rd_count, rd_note = None, False, None, ""
    if lig_ok and args.sc_rmsd:
        elems = coords[0]["lig_elems"]
        adj = perceive_bonds(elems, L, tol=args.bond_tol)
        perms, aut_truncated = graph_automorphisms(
            elems, adj, limit=args.max_automorphisms)
        if aut_truncated:
            report["errors"].append(
                "%s: ligand automorphism search hit the --max-automorphisms cap "
                "(%d); SC-RMSD is an upper bound for this target"
                % (target_id, args.max_automorphisms))
        if args.rdkit_check:
            rd_count, rd_note = rdkit_automorphism_count(elems, L[0])

    # ---- 주머니 잔기. 고정된 기준 후보 하나로 한 번만 정의한다. 어느 쌍을
    #      비교하는지에 정의가 좌우되지 않도록 ----
    pocket_mask = None
    if lig_ok and args.pocket_cutoff > 0:
        ref = 0
        d = np.linalg.norm(X[ref][:, None, :] - L[ref][None, :, :], axis=-1)
        pocket_mask = (d.min(axis=1) <= args.pocket_cutoff)
        if pocket_mask.sum() < 4:
            pocket_mask = None

    iu = np.triu_indices(n, k=1)
    n_pairs = iu[0].size
    d0 = tm_d0(n_common)

    tm = np.eye(n)
    rmsd = np.zeros((n, n))
    gdt = np.eye(n)
    lig_rmsd_g = np.zeros((n, n))
    lig_rmsd_p = np.zeros((n, n))
    lig_cdist = np.zeros((n, n))
    lig_scrmsd_g = np.zeros((n, n))
    lig_scrmsd_p = np.zeros((n, n))

    chunk = max(1, args.chunk)
    for s in range(0, n_pairs, chunk):
        ii = iu[0][s:s + chunk]
        jj = iu[1][s:s + chunk]
        A, B = X[ii], X[jj]

        # 단순 전역 중첩 -> RMSD. 그리고 리간드 비교에 쓸 좌표계
        Arot, R, ca, cb = kabsch_batch(A, B)
        rms = np.sqrt(((Arot - B) ** 2).sum(axis=-1).mean(axis=1))
        rmsd[ii, jj] = rmsd[jj, ii] = rms

        if not lig_only:
            t, best_d2 = tm_score_batch(A, B, d0, n_iter=args.tm_iters,
                                        n_seeds=args.tm_seeds)
            tm[ii, jj] = tm[jj, ii] = t
            g = gdt_ts_from_d2(best_d2)
            gdt[ii, jj] = gdt[jj, ii] = g

        if lig_ok:
            LA, LB = L[ii], L[jj]
            LAg = apply_transform(LA, R, ca, cb)
            lr = np.sqrt(((LAg - LB) ** 2).sum(axis=-1).mean(axis=1))
            lig_rmsd_g[ii, jj] = lig_rmsd_g[jj, ii] = lr
            cd = np.linalg.norm(LAg.mean(axis=1) - LB.mean(axis=1), axis=-1)
            lig_cdist[ii, jj] = lig_cdist[jj, ii] = cd
            if perms is not None:
                sc = sc_rmsd_batch(LAg, LB, perms)
                lig_scrmsd_g[ii, jj] = lig_scrmsd_g[jj, ii] = sc

            if pocket_mask is not None:
                wp = np.tile(pocket_mask.astype(A.dtype), (A.shape[0], 1))
                _, Rp, cap, cbp = kabsch_batch(A, B, wp)
                LAp = apply_transform(LA, Rp, cap, cbp)
                lrp = np.sqrt(((LAp - LB) ** 2).sum(axis=-1).mean(axis=1))
                lig_rmsd_p[ii, jj] = lig_rmsd_p[jj, ii] = lrp
                if perms is not None:
                    scp = sc_rmsd_batch(LAp, LB, perms)
                    lig_scrmsd_p[ii, jj] = lig_scrmsd_p[jj, ii] = scp

    lddt = None
    if args.lddt and not lig_only:
        lddt = np.eye(n)
        D = np.stack([np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
                      for x in X]).astype(np.float32)
        seq_mask = ~np.eye(n_common, dtype=bool)
        lchunk = max(1, args.lddt_chunk)
        for s in range(0, n_pairs, lchunk):
            ii, jj = iu[0][s:s + lchunk], iu[1][s:s + lchunk]
            Dref, Dmod = D[jj], D[ii]
            mask = (Dref < args.lddt_radius) & seq_mask[None, :, :]
            fwd = lddt_ca_batch(Dref, Dmod, mask)
            mask_r = (Dmod < args.lddt_radius) & seq_mask[None, :, :]
            rev = lddt_ca_batch(Dmod, Dref, mask_r)
            val = (fwd + rev) / 2.0        # 대칭이 되도록 맞춘다
            lddt[ii, jj] = lddt[jj, ii] = val

    # ---- contact-lDDT: 두 후보가 단백질의 같은 자리에 같은 방식으로 붙었나 ----
    #
    # 각 리간드 원자 주변 포함 반경 안의 CA를 모으고, 두 후보가 **공통으로 가진**
    # (리간드 원자, CA) 쌍의 거리 차이가 0.5/1/2/4 A 안에 드는 비율을 본다.
    # 거리만 쓰므로 중첩이 필요 없다. 기준을 바꿔 두 번 재고 평균해 대칭으로
    # 만든다. 리간드 대칭은 SC-RMSD와 같은 자기동형 집합에서 최선값을 취한다.
    contact = {}
    if lig_ok and args.contact_lddt and n_lig > 0:
        # (후보, 리간드원자, CA) 거리. float32로 둬도 임계 0.5 A 판정에 충분하고
        # 메모리를 절반으로 줄인다.
        #
        # 멀리 있는 CA를 먼저 뺀다. 어느 후보에서든 최대 반경 안에 한 번이라도
        # 드는 CA만 남기면, 그보다 먼 CA는 어떤 쌍에서도 mask에 걸리지 않으므로
        # 결과가 정확히 같다. 단백질 CA가 수백 개인데 쓰이는 건 포켓 주변
        # 수십 개뿐이라 이 한 줄이 비용의 대부분을 없앤다.
        rmax = max(args.contact_radii)
        near = np.zeros(n_common, dtype=bool)
        for m in range(n):
            d = np.linalg.norm(L[m][:, None, :] - X[m][None, :, :], axis=-1)
            near |= (d.min(axis=0) <= rmax)
        if not near.any():            # 리간드가 어느 후보에서도 단백질 근처에 없다
            near[:] = True
        DLC = np.stack([np.linalg.norm(L[m][:, None, :] - X[m][None, near, :],
                                       axis=-1) for m in range(n)]).astype(np.float32)
        plist = perms if perms is not None else [np.arange(n_lig)]
        cchunk = max(1, args.lddt_chunk)
        for radius in args.contact_radii:
            cl = np.eye(n)
            for s in range(0, n_pairs, cchunk):
                ii, jj = iu[0][s:s + cchunk], iu[1][s:s + cchunk]
                Dref = DLC[jj]
                best = None
                for pm in plist:
                    Dmod = DLC[ii][:, pm, :]
                    fwd = lddt_ca_batch(Dref, Dmod, Dref < radius)
                    rev = lddt_ca_batch(Dmod, Dref, Dmod < radius)
                    v = (fwd + rev) / 2.0
                    best = v if best is None else np.maximum(best, v)
                cl[ii, jj] = cl[jj, ii] = best
            contact[radius] = cl

    # ---- 후보별 행 ----
    models = [c["model"] for c in cands]
    seeds = [c["seed"] for c in cands]
    out_rows = []
    for c in cands:
        out_rows.append(OrderedDict([
            ("candidate_id", c["candidate_id"]),
            ("target_id", target_id),
            ("model", c["model"]),
            ("seed", c["seed"]),
            ("sample", c["sample"]),
            ("cons_n_candidates", n),
            ("cons_n_common_residues", n_common),
            ("cons_n_residues_dropped", residues_dropped),
            ("cons_n_ligand_atoms", n_lig),
            ("cons_ligand_skip_reason", skip),
            ("flag_ligand_index_match_unusable", not lig_ok),
        ]))

    def blank(prefix, suffixes):
        for row in out_rows:
            for suf in suffixes:
                row[prefix + suf] = ""

    if lig_only:                      # 계산하지 않은 지표는 빈 값으로, 같은 순서로
        blank("cons_tm", AGG_SUFFIXES)
        aggregate(rmsd, models, seeds, False, "cons_rmsd_ca", out_rows)
        blank("cons_gdtts", AGG_SUFFIXES)
    else:
        aggregate(tm, models, seeds, True, "cons_tm", out_rows)
        aggregate(rmsd, models, seeds, False, "cons_rmsd_ca", out_rows)
        aggregate(gdt, models, seeds, True, "cons_gdtts", out_rows)
    if lddt is not None:
        aggregate(lddt, models, seeds, True, "cons_lddt", out_rows)
    # 리간드 블록은 계산됐는지와 무관하게 **고정된 순서**로 내보낸다. 그래야
    # 타겟마다 CSV 스키마가 같아서 이어붙일 때 컬럼이 밀리지 않는다. 빈 값은
    # "계산 불가"라는 뜻이고, 이유는 cons_ligand_skip_reason에 적는다.
    #
    for mat, prefix in ((lig_rmsd_g, "cons_ligrmsd_global"),
                        (lig_cdist, "cons_ligcdist"),
                        (lig_rmsd_p, "cons_ligrmsd_pocket"),
                        (lig_scrmsd_g, "cons_ligscrmsd_global"),
                        (lig_scrmsd_p, "cons_ligscrmsd_pocket")):
        computed = lig_ok and (
            prefix not in ("cons_ligrmsd_pocket", "cons_ligscrmsd_pocket")
            or pocket_mask is not None) and (
            "scrmsd" not in prefix or perms is not None)
        if computed:
            aggregate(mat, models, seeds, False, prefix, out_rows)
        else:
            for row in out_rows:
                for suf in AGG_SUFFIXES:
                    row[prefix + suf] = ""
    for radius in args.contact_radii:
        prefix = "cons_contactlddt_r%02d" % int(round(radius))
        if radius in contact:
            aggregate_slim(contact[radius], True, prefix, out_rows)
        else:
            for row in out_rows:
                for suf in CONTACT_SUFFIXES:
                    row[prefix + suf] = ""
    for row in out_rows:
        row["cons_n_ligand_automorphisms"] = (
            int(perms.shape[0]) if lig_ok and perms is not None else "")
        row["flag_ligand_automorphisms_truncated"] = (
            aut_truncated if lig_ok and perms is not None else "")

    # ---- medoid: 나머지 후보들과의 평균 TM이 가장 높은 후보. 빠른 모드에서는
    #      TM이 없으므로 평균 CA RMSD가 가장 작은 후보로 대신한다 ----
    if lig_only:
        medoid = int(np.argmin(rmsd.sum(axis=1) / max(1, n - 1)))
    else:
        medoid = int(np.argmax((tm.sum(axis=1) - np.diag(tm)) / max(1, n - 1)))
    for i, row in enumerate(out_rows):
        row["cons_is_medoid"] = (i == medoid)
        row["cons_tm_to_medoid"] = "" if lig_only else float(tm[i, medoid])
        row["cons_rmsd_to_medoid"] = float(rmsd[i, medoid])
        row["cons_medoid_model"] = models[medoid]

    # ---- 군집: 단백질 접힘과 리간드 자세 ----
    def add_clusters(dist, threshold, prefix):
        labels = average_linkage(dist, threshold)
        sizes = Counter(labels.tolist())
        for i, row in enumerate(out_rows):
            lab = int(labels[i])
            members = [k for k in range(n) if labels[k] == lab]
            mset = Counter(models[k] for k in members)
            row[prefix + "_id"] = lab
            row[prefix + "_size"] = sizes[lab]
            row[prefix + "_frac"] = sizes[lab] / n
            row[prefix + "_n_models"] = len(mset)
            row[prefix + "_model_counts"] = ";".join(
                "%s:%d" % (m, c) for m, c in sorted(mset.items()))
        return labels

    if lig_only:
        prot_labels = None
        blank("cons_cluster", CLUSTER_SUFFIXES)
    else:
        prot_labels = add_clusters(1.0 - tm, 1.0 - args.cluster_tm, "cons_cluster")
    lig_labels, lig_cluster_src = None, ""
    if lig_ok:
        # 쓸 수 있는 가장 좋은 리간드 거리로 군집화한다. 대칭 보정과 주머니
        # 중첩이 둘 다 켜져 있으면 그것을 쓴다
        if perms is not None and pocket_mask is not None:
            src, lig_cluster_src = lig_scrmsd_p, "scrmsd_pocket"
        elif perms is not None:
            src, lig_cluster_src = lig_scrmsd_g, "scrmsd_global"
        elif pocket_mask is not None:
            src, lig_cluster_src = lig_rmsd_p, "rmsd_pocket"
        else:
            src, lig_cluster_src = lig_rmsd_g, "rmsd_global"
        lig_labels = add_clusters(src, args.cluster_lig_rmsd, "cons_ligcluster")
    else:
        for row in out_rows:
            for suf in CLUSTER_SUFFIXES:
                row["cons_ligcluster" + suf] = ""

    for row in out_rows:
        row["cons_n_clusters_target"] = (
            "" if prot_labels is None else int(prot_labels.max()) + 1)
        row["cons_n_ligclusters_target"] = (
            int(lig_labels.max()) + 1 if lig_labels is not None else "")

    # ---- 타겟 단위 보고 ----
    off = ~np.eye(n, dtype=bool)
    model_names = sorted(set(models))
    marr = np.asarray(models)
    cross = {}
    if not lig_only:
        for a in model_names:
            for b in model_names:
                sel = np.outer(marr == a, marr == b) & (off if a == b else True)
                v = tm[sel]
                if v.size:
                    cross["%s-%s" % (a, b)] = round(float(v.mean()), 4)

    report["targets_done"].append({
        "target_id": target_id,
        "n_candidates": n,
        "n_pairs": int(n_pairs),
        "n_common_residues": n_common,
        "n_residues_dropped": residues_dropped,
        "ligand_index_match_ok": lig_ok,
        "n_pocket_residues": int(pocket_mask.sum()) if pocket_mask is not None else 0,
        "ligand_automorphisms": (int(perms.shape[0]) if perms is not None else None),
        "ligand_automorphisms_truncated": aut_truncated,
        "ligand_automorphisms_rdkit_crosscheck": rd_count,
        "ligand_automorphisms_rdkit_note": rd_note,
        "ligand_cluster_metric": lig_cluster_src,
        "lig_rmsd_pocket_offdiag_mean": (
            round(float(lig_rmsd_p[off].mean()), 4)
            if lig_ok and pocket_mask is not None else None),
        "lig_scrmsd_pocket_offdiag_mean": (
            round(float(lig_scrmsd_p[off].mean()), 4)
            if lig_ok and perms is not None and pocket_mask is not None else None),
        "symmetry_correction_mean_gain": (
            round(float((lig_rmsd_p[off] - lig_scrmsd_p[off]).mean()), 4)
            if lig_ok and perms is not None and pocket_mask is not None else None),
        "symmetry_correction_max_gain": (
            round(float((lig_rmsd_p[off] - lig_scrmsd_p[off]).max()), 4)
            if lig_ok and perms is not None and pocket_mask is not None else None),
        "ligand_only": lig_only,
        "tm_d0": round(d0, 4),
        "tm_offdiag_mean": (None if lig_only else round(float(tm[off].mean()), 4)),
        "tm_offdiag_min": (None if lig_only else round(float(tm[off].min()), 4)),
        "rmsd_offdiag_mean": round(float(rmsd[off].mean()), 4),
        "mean_tm_between_models": cross,
        "n_protein_clusters": (None if prot_labels is None
                               else int(prot_labels.max()) + 1),
        "n_ligand_clusters": (int(lig_labels.max()) + 1
                              if lig_labels is not None else None),
        "medoid": cands[medoid]["candidate_id"],
        "seconds": round(time.time() - t0, 2),
    })
    return out_rows


# --------------------------------------------------------------------------
# 자체 점검
# --------------------------------------------------------------------------

def self_test():
    """구조를 회전·평행이동해도 RMSD는 0, TM은 1이 나와야 한다."""
    rng = np.random.default_rng(0)
    N = 120
    P = rng.normal(size=(N, 3)) * 12.0
    theta = 0.7
    Rz = np.array([[math.cos(theta), -math.sin(theta), 0],
                   [math.sin(theta), math.cos(theta), 0],
                   [0, 0, 1]])
    Q = P @ Rz.T + np.array([5.0, -3.0, 9.0])

    A, B = P[None], Q[None]
    Arot, _, _, _ = kabsch_batch(A, B)
    rms = float(np.sqrt(((Arot - B) ** 2).sum(-1).mean()))
    tm, d2 = tm_score_batch(A, B, tm_d0(N))
    gdt = float(gdt_ts_from_d2(d2)[0])

    noisy = Q + rng.normal(size=Q.shape) * 1.0
    tm_n, _ = tm_score_batch(P[None], noisy[None], tm_d0(N))
    rot_n, _, _, _ = kabsch_batch(P[None], noisy[None])
    rms_n = float(np.sqrt(((rot_n - noisy[None]) ** 2).sum(-1).mean()))

    print("self-test: identical-up-to-rigid-motion  rmsd=%.2e  tm=%.6f  gdt=%.4f"
          % (rms, float(tm[0]), gdt))
    print("self-test: 1.0 A gaussian noise          rmsd=%.3f  tm=%.4f"
          % (rms_n, float(tm_n[0])))

    # --- SC-RMSD: 등가인 산소 네 개의 이름표를 바꿔 단 정사면체 PO4는, 대칭
    #     보정을 하면 0이 나오고 하지 않으면 0이 아니어야 한다 ---
    po4_elems = ["P", "O", "O", "O", "O"]
    po4 = np.array([[0.0, 0.0, 0.0],
                    [1.54, 0.0, 0.0],
                    [-0.51, 1.45, 0.0],
                    [-0.51, -0.73, 1.26],
                    [-0.51, -0.73, -1.26]])
    adj = perceive_bonds(po4_elems, po4[None])
    perms, trunc = graph_automorphisms(po4_elems, adj)
    swapped = po4[[0, 2, 1, 4, 3]]          # 산소의 이름표를 바꾼다
    naive = float(np.sqrt(((po4 - swapped) ** 2).sum(-1).mean()))
    sc = float(sc_rmsd_batch(po4[None], swapped[None], perms)[0])
    print("self-test: PO4 oxygen relabelling        automorphisms=%d (expect 24)  "
          "naive=%.3f  sc=%.2e" % (perms.shape[0], naive, sc))

    ok = (rms < 1e-6 and abs(float(tm[0]) - 1.0) < 1e-6 and abs(gdt - 1.0) < 1e-9
          and perms.shape[0] == 24 and not trunc and naive > 1.0 and sc < 1e-9)
    print("self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# 명령줄
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path,
                    help="parse_candidates.py가 만든 CSV")
    ap.add_argument("-o", "--out", type=Path, default=Path("consensus.csv"))
    ap.add_argument("--report", type=Path)
    ap.add_argument("--merge", type=Path,
                    help="후보 표에 합의도 컬럼을 붙인 파일도 함께 쓴다")
    ap.add_argument("--targets", nargs="*",
                    help="이 target_id들만 처리한다")
    ap.add_argument("--ligand-only", action="store_true",
                    help="배포용 빠른 모드. 리간드 관련 합의도만 계산하고 "
                         "TM/GDT/lDDT와 단백질 군집은 건너뛴다(컬럼은 빈 값으로 "
                         "남는다). 최종 모델이 쓰는 feature에는 단백질 합의도가 "
                         "없다")
    ap.add_argument("--lddt", action="store_true",
                    help="중첩 없이 계산하는 CA lDDT도 구한다 (느려짐)")
    ap.add_argument("--lddt-radius", type=float, default=15.0)
    ap.add_argument("--lddt-chunk", type=int, default=48)
    ap.add_argument("--no-contact-lddt", dest="contact_lddt",
                    action="store_false", default=True,
                    help="후보끼리의 접촉 일치(contact-lDDT)를 계산하지 않는다")
    ap.add_argument("--contact-radii", default="6,10",
                    help="contact-lDDT의 포함 반경(A). 쉼표로 구분. 단백질 쪽이 "
                         "CA라서 전체 원자 기준보다 크게 잡는다")
    ap.add_argument("--chunk", type=int, default=512, help="한 묶음에서 처리할 쌍의 개수")
    ap.add_argument("--tm-iters", type=int, default=10)
    ap.add_argument("--tm-seeds", type=int, default=3)
    ap.add_argument("--pocket-cutoff", type=float, default=10.0,
                    help="주머니 CA를 정하는 리간드로부터의 거리(A). 0이면 끔")
    ap.add_argument("--no-sc-rmsd", dest="sc_rmsd", action="store_false",
                    help="대칭 보정 리간드 RMSD를 건너뛴다")
    ap.add_argument("--bond-tol", type=float, default=0.45,
                    help="결합 추론에서 공유결합 반지름 합에 더할 여유(A)")
    ap.add_argument("--max-automorphisms", type=int, default=100000,
                    help="리간드 자기동형 탐색의 상한")
    ap.add_argument("--rdkit-check", action="store_true",
                    help="RDKit이 있으면 자기동형 개수를 대조한다")
    ap.add_argument("--cluster-tm", type=float, default=0.90,
                    help="단백질 군집화의 평균 연결 TM 기준값")
    ap.add_argument("--cluster-lig-rmsd", type=float, default=2.0,
                    help="리간드 군집화의 평균 연결 RMSD 기준값(A)")
    ap.add_argument("--benchmark", action="store_true",
                    help="소요 시간을 찍고 --benchmark-targets 개수로 환산한다")
    ap.add_argument("--benchmark-targets", type=int, default=5000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    # 쉼표로 받은 반경을 숫자로. 중복은 없애고 작은 것부터 둬 컬럼 순서를 고정한다
    args.contact_radii = sorted({float(x) for x in
                                 str(args.contact_radii).split(",") if x.strip()})

    if args.self_test:
        return self_test()
    if not args.candidates:
        ap.error("--candidates is required (or use --self-test)")

    rows = list(csv.DictReader(args.candidates.open(encoding="utf-8")))
    by_target = defaultdict(list)
    for r in rows:
        if args.targets and r["target_id"] not in args.targets:
            continue
        by_target[r["target_id"]].append(r)

    report = {
        "errors": [], "targets_done": [],
        "settings": {
            "tm_iters": args.tm_iters, "tm_seeds": args.tm_seeds,
            "pocket_cutoff": args.pocket_cutoff, "cluster_tm": args.cluster_tm,
            "cluster_lig_rmsd": args.cluster_lig_rmsd, "lddt": args.lddt,
            "ligand_only": args.ligand_only,
            "sc_rmsd": args.sc_rmsd, "bond_tol": args.bond_tol,
            "max_automorphisms": args.max_automorphisms,
        },
        "assumptions": [
            "Candidates of one target are assumed to share a 1:1 residue "
            "correspondence keyed on (chain, auth_seq_id); the intersection is "
            "used and cons_n_residues_dropped reports what was lost.",
            "Ligand atoms are matched BY INDEX, only after verifying every "
            "candidate lists the same element sequence. cons_ligrmsd_* is "
            "therefore symmetry-naive and is an upper bound; cons_ligscrmsd_* is "
            "the symmetry-corrected value (SC-RMSD) and is the one to use.",
            "SC-RMSD minimises over the automorphisms of the ligand's molecular "
            "graph, built from distance-based bond perception with element "
            "labels and NO bond orders -- the standard docking-evaluation "
            "definition (spyrmsd, PoseBusters). Resonance-equivalent atoms such "
            "as terminal phosphate oxygens are therefore interchangeable, which "
            "is the intent. The ligand is not re-superposed onto itself: the "
            "protein frame is kept, so this measures pose agreement.",
            "TM-score uses the standard iterative heuristic over a fixed "
            "correspondence; it estimates, and may slightly underestimate, the "
            "reference TMscore binary.",
            "Pocket residues are defined once from the first candidate of the "
            "target so the definition is pair-independent.",
        ],
    }

    t_start = time.time()
    out_rows = []
    for tid in sorted(by_target):
        cands = []
        for r in by_target[tid]:
            c = load_coords(r["cif_path"])
            if c is None:
                report["errors"].append("%s: cannot read %s"
                                        % (r["candidate_id"], r["cif_path"]))
                continue
            cands.append({"candidate_id": r["candidate_id"], "model": r["model"],
                          "seed": int(r["seed"]), "sample": int(r["sample"]),
                          "coords": c})
        if len(cands) < 2:
            report["errors"].append("%s: fewer than 2 readable candidates" % tid)
            continue
        out_rows += consensus_for_target(tid, cands, args, report)
    elapsed = time.time() - t_start

    if not out_rows:
        print("no consensus rows produced", file=sys.stderr)
        return 1

    fieldnames = list(OrderedDict((k, None) for r in out_rows for k in r))
    if str(args.out) not in ("/dev/null", "nul"):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(out_rows)

    if args.merge:
        cons_by_id = {r["candidate_id"]: r for r in out_rows}
        extra = [c for c in fieldnames
                 if c not in ("candidate_id", "target_id", "model", "seed", "sample")]
        merged_fields = list(rows[0].keys()) + extra
        args.merge.parent.mkdir(parents=True, exist_ok=True)
        with args.merge.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=merged_fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                merged = dict(r)
                merged.update({k: v for k, v in
                               cons_by_id.get(r["candidate_id"], {}).items()
                               if k in extra})
                w.writerow(merged)

    n_targets = len(report["targets_done"])
    total_pairs = sum(t["n_pairs"] for t in report["targets_done"])
    report["timing"] = {
        "seconds_total": round(elapsed, 2),
        "targets": n_targets,
        "pairs": total_pairs,
        "seconds_per_target": round(elapsed / max(1, n_targets), 2),
        "ms_per_pair": round(1000 * elapsed / max(1, total_pairs), 3),
    }
    if args.benchmark:
        per_t = elapsed / max(1, n_targets)
        report["timing"]["extrapolation"] = {
            "targets": args.benchmark_targets,
            "pairs": total_pairs // max(1, n_targets) * args.benchmark_targets,
            "hours_single_core": round(per_t * args.benchmark_targets / 3600, 2),
        }

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("wrote %d rows x %d columns -> %s"
          % (len(out_rows), len(fieldnames), args.out))
    for t in report["targets_done"]:
        print("  %s: %d cand, %d pairs, mean TM %s, %s protein cluster(s), "
              "%s ligand cluster(s), %.1fs"
              % (t["target_id"], t["n_candidates"], t["n_pairs"],
                 "-" if t["tm_offdiag_mean"] is None else "%.4f" % t["tm_offdiag_mean"],
                 t["n_protein_clusters"], t["n_ligand_clusters"], t["seconds"]))
        if t.get("ligand_automorphisms"):
            print("    ligand automorphisms=%s%s  lig RMSD naive %.3f -> SC %.3f "
                  "(mean gain %.3f, max %.3f) A"
                  % (t["ligand_automorphisms"],
                     "" if t["ligand_automorphisms_rdkit_crosscheck"] is None
                     else " (rdkit: %s)" % t["ligand_automorphisms_rdkit_crosscheck"],
                     t["lig_rmsd_pocket_offdiag_mean"] or float("nan"),
                     t["lig_scrmsd_pocket_offdiag_mean"] or float("nan"),
                     t["symmetry_correction_mean_gain"] or float("nan"),
                     t["symmetry_correction_max_gain"] or float("nan")))
    tm_ = report["timing"]
    print("timing: %.1fs total, %.2fs/target, %.3f ms/pair"
          % (tm_["seconds_total"], tm_["seconds_per_target"], tm_["ms_per_pair"]))
    if args.benchmark:
        e = tm_["extrapolation"]
        print("extrapolated: %d targets -> %s pairs, %.1f h single-core"
              % (e["targets"], format(e["pairs"], ","), e["hours_single_core"]))
    if report["errors"]:
        print("errors: %d (see report)" % len(report["errors"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
