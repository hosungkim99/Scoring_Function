#!/usr/bin/env python3
"""
한 타겟의 모든 후보에 대해 정답 기준 품질 label을 계산한다.

파이프라인의 3단계다: y_ij = Q(X_ij, X_i*). 출력은 feature가 아니라 **label**이다.
모든 컬럼에 `label_` 접두사가 붙고, 이 파일은 feature 행렬에 절대 합치면 안 된다.
정답에서 나온 값을 scoring function에 넣으면 답을 흘리는 것이다.

단백질 label (리간드와 전혀 무관):
    label_lddt_ca   중첩 없이 계산한 GT 대비 CA lDDT
    label_tm        TM-score. 정렬된 잔기 수로 정규화
    label_gdt_ts    TM이 최적인 중첩에서의 GDT-TS
    label_rmsd_ca   단순 Kabsch CA RMSD

리간드 label (단백질 좌표계를 유지하므로 자세 정확도를 잰다):
    label_lig_scrmsd_global   정렬된 CA 전체로 중첩한 뒤의 SC-RMSD
    label_lig_scrmsd_pocket   주머니 CA로만 중첩한 뒤의 SC-RMSD
    label_lig_centroid_dist   주머니 중첩에서의 무게중심 거리

GT는 두 가지 형태를 받는다.

  --gt-dir   PLINDER 시스템 디렉터리: receptor.cif + ligand_files/*.sdf.
             이쪽이 낫다. 리간드에 결합 정보가 명시돼 있어 GT 쪽에서 결합을
             추론할 필요가 없다.
  --gt       receptor와 리간드가 함께 든 mmCIF 하나.

잔기 대응은 잔기 번호가 아니라 **서열 정렬**로 정한다. PLINDER의 번호 매김을
파일럿 120개 시스템에서 확인해 보니 서열 위치를 보존하고 있었고(51개는 실험
구조가 흐트러진 자리에 번호 공백이 있었다), 따라서 번호를 써도 되기는 한다.
그래도 정렬을 쓰는 이유는, 그 가정을 타겟마다 확인하고 넘어가기 위해서이며,
번호 규칙이 다른 GT가 와도 견디기 때문이다.

사슬은 동일하게 정렬된 잔기 수가 최대가 되는 일대일 배정으로 맞춘다.
chain_mapping.json은 **일부러 쓰지 않는다.** 그것은 PLINDER의 mmCIF→PDB 사슬
이름 변환표이지 예측 구조로 가는 대응표가 아니며, 예측의 사슬 순서가 다른
이종 다량체에서 서로 다른 단백질을 짝지어 버렸다(6t48: 동일성 21.6%). 동형
다량체에서는 서열만으로 여러 배정이 동점이 되는데, 그때는 후보마다 가장 잘
맞는(lDDT가 가장 높은) 배정으로 채점한다. 다량체 채점의 통상 관례다.

사용법
------
    python pipeline/3_score_vs_gt.py --gt-dir .../systems/<타겟> \\
        --candidates full/cand/<타겟>.csv -o full/lab/<타겟>.csv \\
        --report full/lab/<타겟>.report.json
"""

from __future__ import annotations

import argparse
import importlib.util
import csv
import glob
import json
import math
import os
import sys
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
_cons = _load("consensus", "2_consensus.py")
apply_transform, gdt_ts_from_d2 = _cons.apply_transform, _cons.gdt_ts_from_d2
graph_isomorphisms, kabsch_batch = _cons.graph_isomorphisms, _cons.kabsch_batch
lddt_ca_batch, perceive_bonds = _cons.lddt_ca_batch, _cons.perceive_bonds
tm_d0, tm_score_batch = _cons.tm_d0, _cons.tm_score_batch

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


# --------------------------------------------------------------------------
# 파일 읽기
# --------------------------------------------------------------------------

def _reader(cif_path):
    cols, rows = read_atom_site(Path(cif_path))
    idx = {c: i for i, c in enumerate(cols)}

    def g(row, name, default=""):
        j = idx.get(name)
        return row[j] if j is not None else default

    return rows, g


def _chain_ca(rows, g, want_hetatm=False):
    """사슬별 CA 좌표, 잔기 번호, 한 글자 코드를 파일에 나온 순서대로 돌려준다."""
    per = defaultdict(lambda: {"resid": [], "xyz": [], "seq": []})
    het = defaultdict(lambda: {"elems": [], "xyz": [], "comp": Counter()})
    for r in rows:
        p = (float(g(r, "Cartn_x")), float(g(r, "Cartn_y")), float(g(r, "Cartn_z")))
        if g(r, "group_PDB") == "ATOM":
            if g(r, "label_atom_id") == "CA":
                ch = g(r, "auth_asym_id") or g(r, "label_asym_id")
                per[ch]["resid"].append(int(g(r, "auth_seq_id")))
                per[ch]["xyz"].append(p)
                per[ch]["seq"].append(THREE_TO_ONE.get(g(r, "label_comp_id"), "X"))
        elif want_hetatm:
            key = g(r, "label_asym_id") or g(r, "auth_asym_id")
            # 대문자로 통일한다. 두 글자 원소의 대소문자를 생성 모델마다 다르게
            # 쓴다(af3는 "Cl", 나머지는 "CL").
            het[key]["elems"].append(g(r, "type_symbol").upper())
            het[key]["xyz"].append(p)
            het[key]["comp"][g(r, "label_comp_id")] += 1
    for v in per.values():
        v["xyz"] = np.asarray(v["xyz"], dtype=np.float64)
        v["seq"] = "".join(v["seq"])
    for v in het.values():
        v["xyz"] = np.asarray(v["xyz"], dtype=np.float64)
    return dict(per), dict(het)


def read_sdf(path):
    """V2000 SDF 최소 판독기. 원소, 좌표, 명시된 결합을 읽는다.

    파일에 적힌 결합을 그대로 쓰면 GT 쪽에서 거리로 결합을 추론할 필요가 없다.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 4:
        return None
    counts = lines[3]
    try:                                     # 고정 너비라 원자가 99개를 넘어도 제대로 읽힌다
        na, nb = int(counts[0:3]), int(counts[3:6])
    except ValueError:
        return None
    elems, xyz = [], []
    for line in lines[4:4 + na]:
        f = line.split()
        xyz.append((float(f[0]), float(f[1]), float(f[2])))
        elems.append(f[3].upper())          # 예측 쪽 표기와 맞춘다
    adj = np.zeros((na, na), dtype=bool)
    for line in lines[4 + na:4 + na + nb]:
        try:
            a, b = int(line[0:3]) - 1, int(line[3:6]) - 1
        except ValueError:
            continue
        if 0 <= a < na and 0 <= b < na:
            adj[a, b] = adj[b, a] = True
    return {"elems": elems, "xyz": np.asarray(xyz, dtype=np.float64), "adj": adj}


def load_gt_dir(d):
    """PLINDER 시스템 디렉터리를 읽는다."""
    d = Path(d)
    rows, g = _reader(d / "receptor.cif")
    chains, _ = _chain_ca(rows, g)

    chain_map = {}
    p = d / "chain_mapping.json"
    if p.exists():
        try:
            chain_map = json.loads(p.read_text())
        except Exception:
            chain_map = {}

    ligands = {}
    for f in sorted(glob.glob(str(d / "ligand_files" / "*.sdf"))):
        m = read_sdf(f)
        if m:
            ligands[Path(f).stem] = m
    return {"chains": chains, "chain_map": chain_map, "ligands": ligands,
            "source": str(d)}


def load_gt_cif(path):
    """receptor와 리간드가 함께 든 mmCIF 하나를 읽는다."""
    rows, g = _reader(path)
    chains, het = _chain_ca(rows, g, want_hetatm=True)
    ligands = {}
    for k, v in het.items():
        if len(v["elems"]) == 0:
            continue
        ligands[k] = {"elems": v["elems"], "xyz": v["xyz"], "adj": None}
    return {"chains": chains, "chain_map": {}, "ligands": ligands,
            "source": str(path)}


def load_pred(cif_path):
    rows, g = _reader(cif_path)
    chains, het = _chain_ca(rows, g, want_hetatm=True)
    elems, xyz = [], []
    for v in het.values():
        elems += v["elems"]
        xyz += list(v["xyz"])
    return {"chains": chains,
            "lig_elems": elems,
            "lig_xyz": np.asarray(xyz, dtype=np.float64) if xyz else np.zeros((0, 3))}


# --------------------------------------------------------------------------
# 서열 정렬
# --------------------------------------------------------------------------

def align(a, b, match=2, mismatch=-1, gap=-2):
    """Needleman-Wunsch 전역 정렬. 정렬된 위치 쌍 (i, j)를 돌려준다.

    두 서열은 같은 구성물이므로 사실상 실험 구조에서 빠진 잔기가 어디인지를
    찾는 일이다. 그래도 정렬로 하면 GT의 번호 규칙이 무엇이든 대응이 맞는다.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return []
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    score[0, :] = np.arange(m + 1) * gap
    score[:, 0] = np.arange(n + 1) * gap
    barr = np.frombuffer(b.encode("ascii", "replace"), dtype=np.uint8)
    for i in range(1, n + 1):
        ai = ord(a[i - 1])
        sub = np.where(barr == ai, match, mismatch).astype(np.int32)
        row, prev = score[i], score[i - 1]
        for j in range(1, m + 1):
            row[j] = max(prev[j - 1] + sub[j - 1], prev[j] + gap, row[j - 1] + gap)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if score[i, j] == score[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif score[i, j] == score[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _identical_pairs(gseq, pseq, cache):
    """잔기 종류까지 같은 정렬 위치 (i, j). 서열을 키로 캐시한다."""
    key = (gseq, pseq)
    if key not in cache:
        cache[key] = [(i, j) for i, j in align(gseq, pseq) if gseq[i] == pseq[j]]
    return cache[key]


def plan_chain_assignments(gt, pred0, report, max_ties=6):
    """GT의 각 사슬이 예측의 어느 사슬에 대응하는지 정한다.

    chain_mapping.json은 **쓰지 않는다.** PLINDER 시스템 디렉터리에서 그 파일은
    mmCIF 사슬 id를 PDB 형식 사슬 문자로 바꾸는 표이지 예측 구조로 가는 대응표가
    아니다. 예측의 사슬 순서가 다른 이종 다량체에서 조용히 엉뚱한 짝을 만든다.

    GT 사슬과 예측 사슬의 모든 일대일 배정을, 동일하게 정렬된 잔기 수의 합으로
    채점해 가장 좋은 것을 남긴다. 서열이 같은 사슬(동형 다량체)이 있으면 여러
    배정이 같은 점수를 받는데, 그 동점 배정을 (max_ties 개까지) 전부 돌려주고,
    호출하는 쪽이 후보마다 가장 잘 맞는 것을 고른다. 잔기 번호는 대응에 전혀
    관여하지 않는다.

    배정 목록을 돌려준다. 각 배정은 GT 사슬 순서가 고정된
    (gt_chain, pred_chain, [(gt_idx, pred_idx), ...]) 목록이다.
    """
    gt_chains = sorted(gt["chains"])
    pred_chains = sorted(pred0["chains"])
    cache = {}
    pairs = {(gc, pc): _identical_pairs(gt["chains"][gc]["seq"],
                                        pred0["chains"][pc]["seq"], cache)
             for gc in gt_chains for pc in pred_chains}

    best_score, best = -1, []

    def search(k, used, chosen, score):
        nonlocal best_score, best
        if k == len(gt_chains):
            if score > best_score:
                best_score, best = score, [list(chosen)]
            elif score == best_score:
                best.append(list(chosen))
            return
        gc = gt_chains[k]
        for pc in pred_chains + [None]:           # None: 짝을 찾지 못한 GT 사슬
            if pc is not None and pc in used:
                continue
            gain = len(pairs[(gc, pc)]) if pc is not None else 0
            chosen.append((gc, pc))
            if pc is not None:
                used.add(pc)
            search(k + 1, used, chosen, score + gain)
            if pc is not None:
                used.discard(pc)
            chosen.pop()

    search(0, set(), [], 0)
    if best_score <= 0:
        return []

    # 동점 배정들 사이에서 GT 잔기 집합이 같아야 lDDT 값을 비교할 수
    # 있다. 서로 일치하는 것만 남긴다.
    def gt_index_set(assign):
        return [(gc, tuple(i for i, _ in pairs[(gc, pc)])) for gc, pc in assign
                if pc is not None]
    ref = gt_index_set(best[0])
    ties = [a for a in best if gt_index_set(a) == ref]
    if len(ties) > max_ties:
        report["warnings"].append(
            "%d equally good chain assignments; only the first %d were compared "
            "per candidate" % (len(ties), max_ties))
        ties = ties[:max_ties]

    for gc, pc in ties[0]:
        gseq = gt["chains"][gc]["seq"]
        if pc is None:
            report.setdefault("chain_alignment", []).append({
                "gt_chain": gc, "pred_chain": None, "gt_residues": len(gseq),
                "aligned": 0, "identity": 0.0})
            report["warnings"].append("GT chain %s has no matching prediction chain" % gc)
            continue
        n_id = len(pairs[(gc, pc)])
        n_al = len(align(gseq, pred0["chains"][pc]["seq"]))
        ident = n_id / max(1, n_al)
        report.setdefault("chain_alignment", []).append({
            "gt_chain": gc, "pred_chain": pc, "gt_residues": len(gseq),
            "pred_residues": len(pred0["chains"][pc]["seq"]),
            "aligned": n_al, "identity": round(ident, 4)})
        if ident < 0.95:
            report["warnings"].append(
                "GT chain %s best aligns to prediction chain %s at only %.1f%% "
                "identity" % (gc, pc, 100 * ident))
    report["n_chain_assignments_tied"] = len(ties)
    return [[(gc, pc, pairs[(gc, pc)]) for gc, pc in a if pc is not None]
            for a in ties]


def coords_for_assignment(gt, preds, assign):
    """GT 좌표 (N, 3)와 예측 좌표 (후보 수, N, 3)."""
    G = np.concatenate([gt["chains"][gc]["xyz"][[i for i, _ in pr]]
                        for gc, _, pr in assign])
    X = np.stack([
        np.concatenate([p["chains"][pc]["xyz"][[j for _, j in pr]]
                        for _, pc, pr in assign])
        for p in preds])
    return G, X


def lddt_for(G, X, radius):
    """모든 후보의 G 대비 CA lDDT. 중첩 없이 계산한다."""
    N = len(G)
    Dg = np.linalg.norm(G[:, None] - G[None], axis=-1).astype(np.float32)
    seq_mask = ~np.eye(N, dtype=bool)
    out = np.empty(len(X))
    for sl in np.array_split(np.arange(len(X)), max(1, len(X) // 16)):
        Dm = np.stack([np.linalg.norm(X[i][:, None] - X[i][None], axis=-1)
                       for i in sl]).astype(np.float32)
        Dref = np.repeat(Dg[None], len(sl), axis=0)
        out[sl] = lddt_ca_batch(Dref, Dm, (Dref < radius) & seq_mask[None])
    return out


# --------------------------------------------------------------------------
# 명령줄
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gt-dir", type=Path, help="PLINDER 시스템 디렉터리")
    src.add_argument("--gt", type=Path, help="receptor와 리간드가 함께 든 mmCIF 하나")
    ap.add_argument("--candidates", required=True, type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("labels.csv"))
    ap.add_argument("--report", type=Path)
    ap.add_argument("--target", help="이 target_id만 처리한다")
    ap.add_argument("--pocket-cutoff", type=float, default=10.0)
    ap.add_argument("--lddt-radius", type=float, default=15.0)
    ap.add_argument("--tm-iters", type=int, default=10)
    ap.add_argument("--tm-seeds", type=int, default=3)
    ap.add_argument("--bond-tol", type=float, default=0.45)
    ap.add_argument("--max-automorphisms", type=int, default=100000)
    ap.add_argument("--max-chain-ties", type=int, default=6,
                    help="후보마다 비교할 동점(동형 다량체) 사슬 배정의 최대 개수. "
                         "하나마다 lDDT 계산을 한 번씩 더 한다")
    ap.add_argument("--no-ligand", action="store_true")
    args = ap.parse_args(argv)

    report = {"warnings": [], "errors": [], "assumptions": [
        "Residue correspondence comes from a global sequence alignment rather "
        "than residue numbers. PLINDER numbering does preserve sequence position "
        "(checked on 120 pilot systems, 51 with gaps), so alignment is a "
        "verification of that per target, not a workaround.",
        "Chains are matched by the one-to-one assignment that maximises "
        "identically aligned residues; chain_mapping.json is not used (it is "
        "PLINDER's mmCIF->PDB renaming table). When chains share a sequence, "
        "each candidate is scored under the tied assignment that gives it the "
        "highest lDDT, and TM/GDT/RMSD/ligand labels use that same assignment.",
        "Only aligned positions with identical residue types are scored.",
        "TM-score is normalised by the number of aligned residues; "
        "label_n_common_residues is reported so it can be renormalised.",
        "Ligand atoms are matched by graph isomorphism on the element-labelled "
        "connectivity graph. GT bonds come from the SDF when --gt-dir is used, "
        "and are perceived from distances otherwise.",
        "The ligand is not re-superposed onto itself; the protein frame is kept, "
        "so ligand labels measure pose accuracy.",
    ]}

    gt = load_gt_dir(args.gt_dir) if args.gt_dir else load_gt_cif(args.gt)
    report["gt_source"] = gt["source"]

    rows = [r for r in csv.DictReader(args.candidates.open(encoding="utf-8"))
            if not args.target or r["target_id"] == args.target]
    if not rows:
        print("no candidates", file=sys.stderr)
        return 1
    preds = [load_pred(r["cif_path"]) for r in rows]

    assignments = plan_chain_assignments(gt, preds[0], report,
                                         max_ties=args.max_chain_ties)
    if not assignments:
        print("could not align GT to predictions", file=sys.stderr)
        return 1

    # 동형 다량체(homo-oligomer)에서는 서열만으로는 모든 동점 배정이 똑같이
    # 타당하다. 그래서 label은 후보마다 그 후보가 가장 좋은 점수를 받는 배정을
    # 쓴다. 다량체 채점에서 통상적인 관례이고, 사슬에 어떤 이름이 붙었는지에
    # label이 좌우되지 않게 해 준다.
    G, _ = coords_for_assignment(gt, preds, assignments[0])
    options = [coords_for_assignment(gt, preds, a)[1] for a in assignments]
    lddt_opts = np.stack([lddt_for(G, Xa, args.lddt_radius) for Xa in options])
    pick = np.argmax(lddt_opts, axis=0)
    lddt = lddt_opts[pick, np.arange(len(rows))]
    X = np.stack([options[pick[k]][k] for k in range(len(rows))])
    assign_str = [";".join("%s:%s" % (gc, pc) for gc, pc, _ in a) for a in assignments]
    min_ident = min((a["identity"] for a in report.get("chain_alignment", [])),
                    default=0.0)

    N = len(G)
    if N < 4:
        print("only %d aligned residues" % N, file=sys.stderr)
        return 1
    B = np.repeat(G[None], len(rows), axis=0)
    d0 = tm_d0(N)

    tm, best_d2 = tm_score_batch(X, B, d0, n_iter=args.tm_iters,
                                 n_seeds=args.tm_seeds)
    gdt = gdt_ts_from_d2(best_d2)
    Xr, R, ca_c, cb_c = kabsch_batch(X, B)
    rmsd = np.sqrt(((Xr - B) ** 2).sum(axis=-1).mean(axis=1))

    # ---- 리간드 ----
    n_pred_lig = len(preds[0]["lig_elems"])
    same = all(p["lig_elems"] == preds[0]["lig_elems"] for p in preds)
    lig_ok = (not args.no_ligand) and n_pred_lig > 0 and same
    if not args.no_ligand and n_pred_lig and not same:
        report["warnings"].append(
            "candidates do not share one ligand atom ordering; ligand labels skipped")

    sc_g = np.full(len(rows), np.nan)
    sc_p = np.full(len(rows), np.nan)
    cdist = np.full(len(rows), np.nan)
    matched, matched_comp, n_maps, n_pocket = "", "", 0, 0
    n_unmatched = len(gt["ligands"])

    if lig_ok:
        L = np.stack([p["lig_xyz"] for p in preds])
        pred_adj = perceive_bonds(preds[0]["lig_elems"], L, tol=args.bond_tol)
        cands = []
        for name, info in sorted(gt["ligands"].items()):
            if len(info["elems"]) != n_pred_lig:
                continue
            adj = info["adj"]
            if adj is None:
                adj = perceive_bonds(info["elems"], info["xyz"][None], tol=args.bond_tol)
            maps, trunc = graph_isomorphisms(info["elems"], adj,
                                             preds[0]["lig_elems"], pred_adj,
                                             limit=args.max_automorphisms)
            if maps.shape[0]:
                cands.append((name, info, maps, trunc))
        n_unmatched = len(gt["ligands"]) - len(cands)

        if not cands:
            report["warnings"].append(
                "no GT ligand entity is isomorphic to the modelled ligand")
        else:
            matched = ";".join(c[0] for c in cands)
            matched_comp = ";".join("+".join(sorted(c[1].get("comp", {}))) or c[0]
                                    for c in cands)
            n_maps = sum(c[2].shape[0] for c in cands)
            if any(c[3] for c in cands):
                report["warnings"].append(
                    "isomorphism search truncated; ligand labels are upper bounds")

            ref_xyz = cands[0][1]["xyz"]
            pmask = (np.linalg.norm(G[:, None] - ref_xyz[None], axis=-1).min(axis=1)
                     <= args.pocket_cutoff)
            n_pocket = int(pmask.sum())
            if n_pocket < 4:
                pmask = None
                report["warnings"].append("pocket has <4 CA; pocket labels skipped")

            Lg = apply_transform(L, R, ca_c, cb_c)
            if pmask is not None:
                w = np.tile(pmask.astype(np.float64), (len(rows), 1))
                _, Rp, cap, cbp = kabsch_batch(X, B, w)
                Lp = apply_transform(L, Rp, cap, cbp)

            for _, info, maps, _ in cands:
                ref = np.repeat(info["xyz"][None], len(rows), axis=0)
                for m in maps:
                    sc_g = np.fmin(sc_g, np.sqrt(
                        ((ref - Lg[:, m, :]) ** 2).sum(-1).mean(1)))
                    if pmask is not None:
                        sc_p = np.fmin(sc_p, np.sqrt(
                            ((ref - Lp[:, m, :]) ** 2).sum(-1).mean(1)))
                if pmask is not None:
                    cdist = np.fmin(cdist, np.linalg.norm(
                        Lp.mean(axis=1) - info["xyz"].mean(axis=0), axis=-1))

    gt_res = sum(len(v["seq"]) for v in gt["chains"].values())
    out_rows = []
    for k, r in enumerate(rows):
        out_rows.append(OrderedDict([
            ("candidate_id", r["candidate_id"]), ("target_id", r["target_id"]),
            ("model", r["model"]), ("seed", r["seed"]), ("sample", r["sample"]),
            ("label_lddt_ca", float(lddt[k])),
            ("label_tm", float(tm[k])),
            ("label_gdt_ts", float(gdt[k])),
            ("label_rmsd_ca", float(rmsd[k])),
            ("label_lig_scrmsd_global", float(sc_g[k])),
            ("label_lig_scrmsd_pocket", float(sc_p[k])),
            ("label_lig_centroid_dist", float(cdist[k])),
            ("label_n_common_residues", N),
            ("label_n_gt_residues", gt_res),
            ("label_coverage", round(N / gt_res, 4) if gt_res else ""),
            ("label_tm_d0", round(d0, 4)),
            ("label_n_pocket_residues", n_pocket),
            ("label_lig_gt_entity", matched),
            ("label_n_gt_entities", len(gt["ligands"])),
            ("label_n_gt_entities_unmatched", n_unmatched),
            ("label_chain_assignment", assign_str[pick[k]]),
            ("label_n_chain_assignments_tied", len(assignments)),
            ("label_min_chain_identity", min_ident),
            ("flag_low_chain_identity", min_ident < 0.95),
            ("flag_ligand_label_missing", not lig_ok or math.isnan(sc_g[k])),
        ]))

    fieldnames = list(out_rows[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v)
                        for k, v in r.items()})

    models = sorted({r["model"] for r in rows})

    def rng(model, col):
        v = [r[col] for r in out_rows if r["model"] == model
             and isinstance(r[col], float) and not math.isnan(r[col])]
        return [round(min(v), 4), round(max(v), 4)] if v else None

    cols = ["label_lddt_ca", "label_tm", "label_gdt_ts", "label_rmsd_ca",
            "label_lig_scrmsd_global", "label_lig_scrmsd_pocket",
            "label_lig_centroid_dist"]
    report.update({
        "n_candidates": len(out_rows), "n_common_residues": N,
        "n_gt_residues": gt_res, "tm_d0": round(d0, 4),
        "n_pocket_residues": n_pocket,
        "gt_ligand_entities": {k: len(v["elems"]) for k, v in gt["ligands"].items()},
        "matched_gt_entities": matched, "n_isomorphisms_used": n_maps,
        "n_predicted_ligand_atoms": n_pred_lig,
        "per_model_min_max": {m: {c: rng(m, c) for c in cols} for m in models},
    })
    best = max(out_rows, key=lambda r: r["label_tm"])
    report["oracle_by_tm"] = {"candidate_id": best["candidate_id"],
                              "label_tm": round(best["label_tm"], 4)}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("wrote %d labels x %d columns -> %s"
          % (len(out_rows), len(fieldnames), args.out))
    for a in report.get("chain_alignment", []):
        print("  align %s -> %s : %d/%d aligned, identity %.1f%%"
              % (a["gt_chain"], a["pred_chain"], a["aligned"], a["gt_residues"],
                 100 * a["identity"]))
    print("  scored residues %d, TM d0 %.3f, pocket CA %d" % (N, d0, n_pocket))
    print("  GT ligands: %s | matched: %s (%d isomorphisms)"
          % (", ".join("%s(%d)" % (k, len(v["elems"]))
                       for k, v in sorted(gt["ligands"].items())),
             matched or "none", n_maps))
    print("  %-6s %13s %13s %13s %15s" % ("model", "lDDT", "TM", "GDT-TS", "ligSC"))
    for m in models:
        f = lambda v: "%.3f~%.3f" % (v[0], v[1]) if v else "-"
        print("  %-6s %13s %13s %13s %15s"
              % (m, f(rng(m, "label_lddt_ca")), f(rng(m, "label_tm")),
                 f(rng(m, "label_gdt_ts")), f(rng(m, "label_lig_scrmsd_pocket"))))
    for w_ in report["warnings"]:
        print("  WARNING: %s" % w_, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
