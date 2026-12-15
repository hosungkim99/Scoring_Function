#!/usr/bin/env python3
"""
"구조 하나"에서 나오는 feature를 한 번에 뽑는다 -- 물리 타당성, 원소쌍 접촉,
그리고 포켓 계산에 쓸 접촉 잔기 목록.

왜 한 스크립트인가
------------------
셋 다 같은 구조 파일을 읽는다. 2026-10-06 측정에서 이 파이프라인의 상한이
**공유 저장소 읽기**임이 드러났다 -- 작업자를 5명에서 91명으로 18배 늘렸는데
처리량은 분당 10개에서 19개로 2배도 오르지 않았다. 타겟마다 구조 파일 100개를
여는 것이 병목이라, 계산이 2초든 20초든 한 번 훑는 데 3~4시간이 걸린다.
따로 두면 그만큼 곱해진다. 그래서 한 번 읽고 전부 뽑는다.

다른 feature 계열과의 관계: 합의도와 contact-lDDT는 2_consensus.py가, 포켓
점수는 7_pocket.py가 맡는다. 7_pocket은 여기서 낸 접촉 잔기 파일을 쓰므로
구조 파일을 다시 읽지 않고, P2Rank를 대표 구조 하나에만 돌린다.

세 묶음
-------
pb_*   PoseBusters 검사(config "dock"): 분자 재구성, 연결성, 결합 길이와 각도,
       내부 충돌, 고리·이중결합 평면성, 내부 에너지 비, 단백질과의 최소 거리,
       부피 겹침. 통과 여부와 그 바탕이 된 연속값을 함께 낸다.
geo_*  좌표에서 직접 계산: 접촉 수, van der Waals 충돌 깊이, 매립 비율
       (Shrake-Rupley SASA), 극성/소수성/하전 접촉, 리간드 내부 형태.
cont_* 원소쌍 접촉(RF-Score 방식). 단백질 4원소 x 리간드 6묶음 = 24.

geo_* 블록은 분자를 재구성하지 못해도 계산된다. 후보가 조용히 빠지면 비교가
깨지므로 phys_skip_reason에 사유를 남기고 행은 남긴다.

정답 구조는 쓰지 않는다. 리간드의 화학 정보는 생성 모델에 **입력으로 준**
SMILES(<distill-dir>/<target>/ligands/<CCD>.smi)에서 오고, 실험 구조에서
오지 않는다.

스키마는 고정이다. 어떤 타겟이든 같은 컬럼이 같은 순서로 나온다.

사용법
------
    python 6_structure_features.py --candidates full/cand/<타겟>.csv \
        -o full/struct/<타겟>.csv --distill-dir .../distill_results \
        --report full/struct/<타겟>.report.json
    python 6_structure_features.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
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

# van der Waals radii (A), Bondi; anything unlisted gets 1.7
VDW = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80,
       "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "B": 1.92, "SE": 1.90,
       "SI": 2.10, "MG": 1.73, "ZN": 1.39, "FE": 2.00, "MN": 2.00, "CA": 2.31,
       "NA": 2.27, "K": 2.75, "CU": 1.40, "CO": 2.00, "NI": 1.63}
POLAR = {"N", "O"}
APOLAR = {"C", "S"}
CATION_ATOMS = {("ARG", "NH1"), ("ARG", "NH2"), ("ARG", "NE"), ("LYS", "NZ"),
                ("HIS", "ND1"), ("HIS", "NE2")}
ANION_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
SKIP_HET = {"HOH", "DOD", "WAT"}

# PoseBusters columns we keep, as (its name in the full report, our suffix).
# Pinned against the installed version's output, because a molecule that fails
# a check early produces fewer columns and the schema must not depend on that.
# The cofactor and water checks are left out: this set-up has neither, so they
# are constant and carry no ranking information.
PB_BOOL = [
    ("sanitization", "sanitization"),
    ("inchi_convertible", "inchi_convertible"),
    ("all_atoms_connected", "all_atoms_connected"),
    ("bond_lengths", "bond_lengths"),
    ("bond_angles", "bond_angles"),
    ("internal_steric_clash", "internal_steric_clash"),
    ("aromatic_ring_flatness", "aromatic_ring_flatness"),
    ("double_bond_flatness", "double_bond_flatness"),
    ("internal_energy", "internal_energy"),
    ("protein-ligand_maximum_distance", "protein_ligand_max_distance"),
    ("minimum_distance_to_protein", "minimum_distance_to_protein"),
    ("volume_overlap_with_protein", "volume_overlap_with_protein"),
]
# The continuous quantities behind those checks. A pass/fail flag is nearly
# constant across a target's candidates; the underlying number is what actually
# separates them, so these matter more than the booleans for ranking.
PB_NUM = [
    ("shortest_bond_relative_length", "shortest_bond_rel"),
    ("longest_bond_relative_length", "longest_bond_rel"),
    ("number_short_outlier_bonds", "n_short_bonds"),
    ("number_long_outlier_bonds", "n_long_bonds"),
    ("most_extreme_relative_angle", "most_extreme_rel_angle"),
    ("number_outlier_angles", "n_outlier_angles"),
    ("shortest_noncovalent_relative_distance", "shortest_noncov_rel"),
    ("number_clashes", "n_internal_clashes"),
    ("aromatic_ring_maximum_distance_from_plane", "ring_max_dist_plane"),
    ("double_bond_maximum_distance_from_plane", "dbond_max_dist_plane"),
    ("mol_pred_energy", "energy"),
    ("ensemble_avg_energy", "energy_ensemble_avg"),
    ("energy_ratio", "energy_ratio"),
    ("smallest_distance_protein", "min_dist_protein"),
    ("num_pairwise_clashes_protein", "n_clashes_protein"),
    ("most_extreme_relative_distance_protein", "most_extreme_rel_dist_protein"),
    ("volume_overlap_protein", "volume_overlap_protein"),
]

# ---- 원소쌍 접촉 (RF-Score 방식) ----
#
# RF-Score 원본은 단백질 4원소 x 리간드 9원소 = 36이다. 그건 결합 친화도 예측용
# 이고, 거기서는 타겟마다 리간드가 달라 원소 조성 자체가 정보다. 우리는 한 타겟
# 안에서 같은 리간드의 포즈를 비교하므로, 리간드에 없는 원소의 열은 그 타겟의
# 후보 100개에서 전부 0이고 타겟 내 중심화를 거치면 순위에 기여하지 못한다.
# P·F·Cl·Br·I는 상당수 리간드에 없어 20개 열이 대부분의 타겟에서 죽는다.
# 그래서 희귀 원소를 묶어 4 x 6 = 24로 둔다.
PROT_ELEMS = ("C", "N", "O", "S")
LIG_GROUPS = ("C", "N", "O", "S", "HAL", "OTH")
HALOGENS = {"F", "CL", "BR", "I"}
PAIR_COLS = ["cont_%s_%s" % (p, l) for p in PROT_ELEMS for l in LIG_GROUPS]
CONTACT_CUTOFF = 4.0


def lig_group(elem):
    """리간드 원소를 6묶음 중 하나로. 희귀 원소를 묶어 죽은 열을 없앤다."""
    if elem in ("C", "N", "O", "S"):
        return elem
    if elem in HALOGENS:
        return "HAL"
    return "OTH"


def pair_counts(st, cutoff=CONTACT_CUTOFF):
    """원소 조합마다 cutoff 안의 원자쌍 개수. 수소는 load_structure가 이미 뺐다."""
    out = {c: 0 for c in PAIR_COLS}
    P, L = st["prot_xyz"], st["lig_xyz"]
    if P.shape[0] == 0 or L.shape[0] == 0:
        return out
    # 리간드 주변 상자 밖의 단백질 원자를 먼저 뺀다. 단백질이 수천 원자인데
    # 접촉에 관여하는 건 수십 개뿐이다.
    lo, hi = L.min(axis=0) - cutoff, L.max(axis=0) + cutoff
    keep = np.all((P >= lo) & (P <= hi), axis=1)
    if not keep.any():
        return out
    pel = np.asarray(st["prot_elem"])[keep]
    lgr = np.asarray([lig_group(e) for e in st["lig_elem"]])
    near = np.linalg.norm(P[keep][:, None, :] - L[None, :, :], axis=-1) <= cutoff
    for pe in PROT_ELEMS:
        pm = (pel == pe)
        if not pm.any():
            continue
        sub = near[pm]
        for lg in LIG_GROUPS:
            lm = (lgr == lg)
            if lm.any():
                out["cont_%s_%s" % (pe, lg)] = int(sub[:, lm].sum())
    return out


def contact_residue_keys(st, cutoff=CONTACT_CUTOFF):
    """리간드 중원자에서 cutoff 안에 중원자가 하나라도 있는 잔기들.

    P2Rank가 포켓을 "체인_번호"로 주므로 같은 표기로 돌려준다. 7_pocket.py가
    이 값을 받아 쓰면 구조 파일을 다시 읽지 않아도 된다.
    """
    P, L = st["prot_xyz"], st["lig_xyz"]
    if P.shape[0] == 0 or L.shape[0] == 0:
        return []
    lo, hi = L.min(axis=0) - cutoff, L.max(axis=0) + cutoff
    keep = np.all((P >= lo) & (P <= hi), axis=1)
    if not keep.any():
        return []
    idx = np.where(keep)[0]
    near = (np.linalg.norm(P[keep][:, None, :] - L[None, :, :], axis=-1)
            <= cutoff).any(axis=1)
    seen, out = set(), []
    for i in idx[near]:
        ch, seq = st["prot_key"][i]
        k = "%s_%s" % (ch, seq)
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


GEO_COLS = [
    "geo_n_lig_atoms", "geo_min_dist_prot_lig", "geo_n_contacts_40",
    "geo_n_contacts_45", "geo_n_vdw_clashes", "geo_clash_depth_sum",
    "geo_clash_depth_max", "geo_n_pocket_residues", "geo_lig_sasa_free",
    "geo_lig_sasa_bound", "geo_buried_frac", "geo_n_exposed_atoms",
    "geo_polar_contacts", "geo_hydrophobic_contacts", "geo_charged_contacts",
    "geo_polar_frac_of_contacts", "geo_lig_rgyr", "geo_lig_max_pairdist",
    "geo_lig_min_self_dist", "geo_lig_n_self_clashes",
    "geo_dist_lig_to_prot_centroid",
]
OUT_COLS = (["candidate_id", "target_id", "model", "seed", "sample",
             "phys_ok", "phys_skip_reason", "phys_n_smiles_atoms"]
            + GEO_COLS
            + ["pb_" + c for _, c in PB_BOOL] + ["pb_" + c for _, c in PB_NUM]
            + ["pb_n_checks", "pb_n_passed", "pb_all_passed"]
            + PAIR_COLS + ["cont_n_prot_atoms", "cont_n_lig_atoms"])


# --------------------------------------------------------------------------
# structure loading
# --------------------------------------------------------------------------

def load_structure(cif_path, want_ccd=""):
    """Protein heavy atoms and the ligand of interest, from one prediction.

    HETATM records are grouped by (chain, residue); the group whose component id
    matches the target's CCD code is the ligand. Without a match the largest
    group wins, which also keeps ions (MG, ZN) from being taken for the ligand.
    """
    cols, rows = read_atom_site(Path(cif_path))
    if not cols:
        return None
    idx = {c: i for i, c in enumerate(cols)}

    def get(row, name, default=""):
        j = idx.get(name)
        return row[j] if j is not None else default

    prot = {"xyz": [], "elem": [], "res": [], "atom": [], "key": []}
    het = defaultdict(lambda: {"xyz": [], "elem": [], "comp": ""})
    for row in rows:
        elem = (get(row, "type_symbol") or "").upper()
        if elem == "H" or elem == "D":
            continue
        try:
            xyz = (float(get(row, "Cartn_x")), float(get(row, "Cartn_y")),
                   float(get(row, "Cartn_z")))
        except ValueError:
            continue
        comp = (get(row, "label_comp_id") or "").upper()
        chain = get(row, "auth_asym_id") or get(row, "label_asym_id")
        seq = get(row, "auth_seq_id") or get(row, "label_seq_id")
        if get(row, "group_PDB") == "ATOM":
            prot["xyz"].append(xyz)
            prot["elem"].append(elem)
            prot["res"].append(comp)
            prot["atom"].append(get(row, "label_atom_id"))
            prot["key"].append((chain, seq))
        elif comp not in SKIP_HET:
            g = het[(chain, seq, comp)]
            g["xyz"].append(xyz)
            g["elem"].append(elem)
            g["comp"] = comp

    lig = None
    if het:
        want = (want_ccd or "").upper()
        named = [g for k, g in het.items() if g["comp"] == want]
        lig = max(named or list(het.values()), key=lambda g: len(g["xyz"]))
    return {
        "prot_xyz": np.asarray(prot["xyz"], float).reshape(-1, 3),
        "prot_elem": prot["elem"], "prot_res": prot["res"],
        "prot_atom": prot["atom"], "prot_key": prot["key"],
        "lig_xyz": np.asarray(lig["xyz"], float).reshape(-1, 3) if lig
        else np.zeros((0, 3)),
        "lig_elem": lig["elem"] if lig else [],
        "lig_comp": lig["comp"] if lig else "",
    }


# --------------------------------------------------------------------------
# geometry features
# --------------------------------------------------------------------------

def sphere_points(n=92):
    """Roughly uniform points on the unit sphere (golden spiral)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)

SPHERE = sphere_points(92)
PROBE = 1.4


def sasa(target_xyz, target_r, other_xyz=None, other_r=None):
    """Shrake-Rupley SASA of the target atoms, per atom (A^2).

    With other_* given, those atoms occlude but get no area of their own -- that
    is how the buried fraction is obtained: ligand alone vs ligand + protein.
    """
    if len(target_xyz) == 0:
        return np.zeros(0)
    xyz = target_xyz if other_xyz is None or len(other_xyz) == 0 else \
        np.vstack([target_xyz, other_xyz])
    r = target_r if other_r is None or len(other_r) == 0 else \
        np.concatenate([target_r, other_r])
    r = r + PROBE
    out = np.zeros(len(target_xyz))
    for i in range(len(target_xyz)):
        d = np.linalg.norm(xyz - xyz[i], axis=1)
        nb = np.where((d < r + r[i]) & (d > 1e-6))[0]
        pts = target_xyz[i] + r[i] * SPHERE
        if len(nb):
            dist = np.linalg.norm(pts[:, None, :] - xyz[nb][None, :, :], axis=2)
            free = np.all(dist >= r[nb][None, :], axis=1)
        else:
            free = np.ones(len(pts), bool)
        out[i] = 4 * math.pi * r[i] ** 2 * free.mean()
    return out


def geo_features(st):
    """Contact, clash, burial and compactness features. Always defined."""
    f = {c: "" for c in GEO_COLS}
    L, P = st["lig_xyz"], st["prot_xyz"]
    f["geo_n_lig_atoms"] = len(L)
    if len(L) == 0 or len(P) == 0:
        return f

    lr = np.array([VDW.get(e, 1.7) for e in st["lig_elem"]])
    pr = np.array([VDW.get(e, 1.7) for e in st["prot_elem"]])
    d = np.linalg.norm(L[:, None, :] - P[None, :, :], axis=2)   # (nl, np)
    f["geo_min_dist_prot_lig"] = float(d.min())
    f["geo_n_contacts_40"] = int((d < 4.0).sum())
    f["geo_n_contacts_45"] = int((d < 4.5).sum())

    overlap = (lr[:, None] + pr[None, :] - 0.5) - d
    clash = overlap > 0
    f["geo_n_vdw_clashes"] = int(clash.sum())
    f["geo_clash_depth_sum"] = float(overlap[clash].sum()) if clash.any() else 0.0
    f["geo_clash_depth_max"] = float(overlap.max()) if clash.any() else 0.0

    near = np.where((d < 4.5).any(axis=0))[0]
    f["geo_n_pocket_residues"] = len({st["prot_key"][j] for j in near})

    lig_polar = np.array([e in POLAR for e in st["lig_elem"]])
    lig_apol = np.array([e in APOLAR for e in st["lig_elem"]])
    pro_polar = np.array([e in POLAR for e in st["prot_elem"]])
    pro_apol = np.array([e in APOLAR for e in st["prot_elem"]])
    pol = int(((d < 3.5) & lig_polar[:, None] & pro_polar[None, :]).sum())
    apo = int(((d < 4.5) & lig_apol[:, None] & pro_apol[None, :]).sum())
    charged = np.array([(r, a) in CATION_ATOMS or (r, a) in ANION_ATOMS
                        for r, a in zip(st["prot_res"], st["prot_atom"])])
    f["geo_polar_contacts"] = pol
    f["geo_hydrophobic_contacts"] = apo
    f["geo_charged_contacts"] = int(((d < 4.0) & lig_polar[:, None]
                                     & charged[None, :]).sum())
    f["geo_polar_frac_of_contacts"] = pol / (pol + apo) if (pol + apo) else ""

    # burial: only protein atoms that can reach the ligand matter
    sel = np.where(d.min(axis=0) < 12.0)[0]
    free = sasa(L, lr)
    bound = sasa(L, lr, P[sel], pr[sel])
    f["geo_lig_sasa_free"] = float(free.sum())
    f["geo_lig_sasa_bound"] = float(bound.sum())
    f["geo_buried_frac"] = float(1 - bound.sum() / free.sum()) if free.sum() > 0 else ""
    f["geo_n_exposed_atoms"] = int((bound > 5.0).sum())

    c = L.mean(axis=0)
    f["geo_lig_rgyr"] = float(np.sqrt(((L - c) ** 2).sum(axis=1).mean()))
    if len(L) > 1:
        dl = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=2)
        f["geo_lig_max_pairdist"] = float(dl.max())
        iu = np.triu_indices(len(L), 1)
        f["geo_lig_min_self_dist"] = float(dl[iu].min())
        f["geo_lig_n_self_clashes"] = int((dl[iu] < 1.2).sum())
    f["geo_dist_lig_to_prot_centroid"] = float(np.linalg.norm(c - P.mean(axis=0)))
    return f


# --------------------------------------------------------------------------
# molecule rebuilding and PoseBusters
# --------------------------------------------------------------------------

def build_mol(st, smiles):
    """Rebuild the predicted ligand as a molecule: connectivity from the
    predicted coordinates, bond orders and charges from the input SMILES.

    Returns (mol, reason). A failure here is itself informative -- coordinates
    that cannot be matched to the known molecule are bad coordinates -- so the
    reason is kept as a feature rather than raising.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds

    tmpl = Chem.MolFromSmiles(smiles) if smiles else None
    if tmpl is None:
        return None, "no_smiles"
    tmpl_n = tmpl.GetNumAtoms()
    if len(st["lig_xyz"]) != tmpl_n:
        return None, "atom_count_mismatch"

    rw = Chem.RWMol()
    conf = Chem.Conformer(len(st["lig_xyz"]))
    for i, (e, xyz) in enumerate(zip(st["lig_elem"], st["lig_xyz"])):
        a = Chem.Atom(e.capitalize())
        a.SetNoImplicit(True)
        rw.AddAtom(a)
        conf.SetAtomPosition(i, [float(v) for v in xyz])
    mol = rw.GetMol()
    mol.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
    except Exception:
        return None, "connectivity_failed"
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None, "template_match_failed"
    return mol, ""


def protein_pdb_block(st, lig_xyz, cutoff=15.0):
    """PDB block of the protein atoms near the ligand, for PoseBusters.

    The whole protein is not needed for distance and volume checks and a large
    complex would dominate the runtime.
    """
    P = st["prot_xyz"]
    if len(lig_xyz) and len(P):
        d = np.linalg.norm(P[:, None, :] - lig_xyz[None, :, :], axis=2).min(axis=1)
        sel = np.where(d < cutoff)[0]
    else:
        sel = np.arange(len(P))
    lines = []
    for n, j in enumerate(sel, start=1):
        ch, seq = st["prot_key"][j]
        try:
            seq_i = int(seq)
        except (TypeError, ValueError):
            seq_i = n
        x, y, z = P[j]
        name = (st["prot_atom"][j] or "X")[:4]
        lines.append("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s"
                     % (n, name, st["prot_res"][j][:3], (ch or "A")[:1], seq_i,
                        x, y, z, st["prot_elem"][j][:2].capitalize()))
    lines.append("END")
    return "\n".join(lines)


def pb_row(buster, mol, prot_block, matched):
    """Run PoseBusters on one candidate and map its report to our columns."""
    from rdkit import Chem

    out = {"pb_" + c: "" for _, c in PB_BOOL + PB_NUM}
    out["pb_n_checks"] = out["pb_n_passed"] = out["pb_all_passed"] = ""
    cond = Chem.MolFromPDBBlock(prot_block, sanitize=False, removeHs=False,
                                proximityBonding=False)
    if cond is None:
        return out, "protein_mol_failed"
    try:
        df = buster.bust([mol], None, cond, full_report=True)
    except Exception as exc:
        return out, "posebusters_failed:%s" % type(exc).__name__
    if len(df) == 0:
        return out, "posebusters_empty"
    rec = {str(k).lower(): v for k, v in df.iloc[0].to_dict().items()}
    n_check = n_pass = 0
    for key, col in PB_BOOL:
        v = rec.get(key)
        if isinstance(v, (bool, np.bool_)):
            out["pb_" + col] = int(bool(v))
            n_check += 1
            n_pass += int(bool(v))
            matched[col] = key
    for key, col in PB_NUM:
        v = rec.get(key)
        if isinstance(v, (int, float, np.integer, np.floating)) \
                and not isinstance(v, (bool, np.bool_)):
            v = float(v)
            out["pb_" + col] = v if np.isfinite(v) else ""
            matched[col] = key
    out["pb_n_checks"] = n_check
    out["pb_n_passed"] = n_pass
    out["pb_all_passed"] = int(n_check > 0 and n_pass == n_check)
    return out, ""


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def find_smiles(distill_dir, target_id, ccd):
    """SMILES given to the generators: <target>/ligands/<CCD>.smi (one line:
    'SMILES<TAB>name'). This is generator input, never the answer."""
    d = Path(distill_dir) / target_id / "ligands"
    cands = []
    if ccd:
        cands.append(d / ("%s.smi" % ccd.upper()))
        cands.append(d / ("%s.smi" % ccd))
    cands += sorted(d.glob("*.smi")) if d.is_dir() else []
    for p in cands:
        if p.is_file():
            txt = p.read_text().strip().split("\n")[0]
            return txt.split()[0] if txt else "", p.name
    return "", ""


def run(args):
    t0 = time.time()
    rows = list(csv.DictReader(open(args.candidates, newline="")))
    if args.max_candidates:
        rows = rows[:args.max_candidates]
    if not rows:
        raise SystemExit("no candidates in %s" % args.candidates)
    target_id = rows[0].get("target_id", "")
    ccd = (rows[0].get("ligand_ccd") or "").strip()
    smiles, smi_file = ("", "")
    if args.smiles:
        smiles = args.smiles
    elif args.distill_dir:
        smiles, smi_file = find_smiles(args.distill_dir, target_id, ccd)

    buster = None
    if not args.no_posebusters:
        try:
            from posebusters import PoseBusters
            buster = PoseBusters(config="dock")
        except Exception as exc:
            print("PoseBusters unavailable (%s); geo_* only" % type(exc).__name__,
                  file=sys.stderr)

    n_smiles_atoms = ""
    if smiles:
        try:
            from rdkit import Chem
            m = Chem.MolFromSmiles(smiles)
            n_smiles_atoms = m.GetNumAtoms() if m is not None else ""
        except ImportError:
            pass

    report = {"target_id": target_id, "ligand_ccd": ccd, "smiles": smiles,
              "n_smiles_atoms": n_smiles_atoms,
              "smiles_file": smi_file, "n_candidates": len(rows),
              "skip_reasons": Counter(), "pb_numeric_matched": {},
              "posebusters": buster is not None}
    matched = {}
    out_rows = []
    # 접촉 잔기는 본 표에 넣지 않고 옆 파일로 뺀다. 후보당 수십 개라 합본에
    # 넣으면 100 MB 넘게 불어나는데, 쓰는 곳은 7_pocket.py 하나뿐이다.
    res_rows = []
    for r in rows:
        row = {c: "" for c in OUT_COLS}
        for k in ("candidate_id", "target_id", "model", "seed", "sample"):
            row[k] = r.get(k, "")
        try:
            st = load_structure(r.get("cif_path", ""), ccd)
        except Exception:
            st = None            # one unreadable file must not kill the target
        if st is None or len(st["lig_xyz"]) == 0:
            why = "cif_unreadable" if st is None else "no_ligand_atoms"
            row["phys_ok"] = 0
            row["phys_skip_reason"] = why
            report["skip_reasons"][why] += 1
            out_rows.append(row)
            continue
        row.update(geo_features(st))
        row.update(pair_counts(st))
        row["cont_n_prot_atoms"] = int(st["prot_xyz"].shape[0])
        row["cont_n_lig_atoms"] = int(st["lig_xyz"].shape[0])
        res_rows.append((row["candidate_id"], contact_residue_keys(st)))
        row["phys_n_smiles_atoms"] = n_smiles_atoms

        mol, reason = (None, "posebusters_off")
        if buster is not None:
            mol, reason = build_mol(st, smiles)
        if mol is not None:
            pb, reason = pb_row(buster, mol, protein_pdb_block(st, st["lig_xyz"]),
                                matched)
            row.update(pb)
        # with PoseBusters off the geo_* block is still complete, so that is
        # not a failed candidate
        row["phys_ok"] = int(reason in ("", "posebusters_off"))
        row["phys_skip_reason"] = reason
        if reason:
            report["skip_reasons"][reason] += 1
        out_rows.append(row)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_COLS, extrasaction="raise")
        w.writeheader()
        w.writerows(out_rows)

    # 접촉 잔기는 옆 파일로. 7_pocket.py만 쓰고, 합본에 넣으면 100 MB 넘게 불어난다.
    res_path = args.residues or (str(args.out) + ".residues.tsv")
    with open(res_path, "w", encoding="utf-8") as fh:
        fh.write("candidate_id\t residues\n".replace(" ", ""))
        for cid, keys in res_rows:
            fh.write("%s\t%s\n" % (cid, " ".join(keys)))

    report["skip_reasons"] = dict(report["skip_reasons"])
    report["contact_cutoff"] = CONTACT_CUTOFF
    report["dead_pair_columns"] = sorted(
        c for c in PAIR_COLS
        if all(r.get(c, "") in ("", 0) for r in out_rows))
    report["pb_numeric_matched"] = matched
    report["pb_numeric_missing"] = [c for _, c in PB_BOOL + PB_NUM
                                    if c not in matched]
    report["seconds"] = round(time.time() - t0, 1)
    report["seconds_per_candidate"] = round((time.time() - t0) / len(rows), 2)
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    print("%s: %d candidates, %.1fs (%.2fs each), ok %d, skips %s"
          % (target_id, len(rows), report["seconds"],
             report["seconds_per_candidate"],
             sum(1 for r in out_rows if r["phys_ok"] == 1),
             report["skip_reasons"] or "-"))
    if report["pb_numeric_missing"] and buster is not None:
        print("PoseBusters columns not found: %s"
              % report["pb_numeric_missing"], file=sys.stderr)
    return 0


def self_test():
    """Two atoms 1 A apart inside a carbon: SASA and clash arithmetic."""
    a = np.array([[0.0, 0.0, 0.0]])
    s = sasa(a, np.array([1.7]))
    exact = 4 * math.pi * (1.7 + PROBE) ** 2
    assert abs(s[0] - exact) < 1e-6, (s[0], exact)
    two = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    s2 = sasa(two, np.array([1.7, 1.7]))
    assert abs(s2.sum() - 2 * exact) < 1e-6
    close = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    s3 = sasa(close, np.array([1.7, 1.7]))
    assert s3.sum() < 2 * exact * 0.9, s3
    st = {"lig_xyz": np.array([[0.0, 0.0, 0.0]]), "lig_elem": ["C"],
          "prot_xyz": np.array([[3.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
          "prot_elem": ["C", "C"], "prot_res": ["ALA", "ALA"],
          "prot_atom": ["CB", "CB"], "prot_key": [("A", "1"), ("A", "2")]}
    f = geo_features(st)
    assert f["geo_n_contacts_40"] == 1 and f["geo_n_pocket_residues"] == 1, f
    # two carbons at 3.0 A: 1.7 + 1.7 - 0.5 = 2.9 < 3.0, so no clash yet
    assert f["geo_n_vdw_clashes"] == 0, f
    st["prot_xyz"] = np.array([[2.5, 0.0, 0.0], [20.0, 0.0, 0.0]])
    f2 = geo_features(st)
    assert f2["geo_n_vdw_clashes"] == 1 and abs(f2["geo_clash_depth_sum"] - 0.4) < 1e-9, f2
    assert f2["geo_buried_frac"] > f["geo_buried_frac"], (f["geo_buried_frac"],
                                                          f2["geo_buried_frac"])
    print("self-test OK")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", help="per-target CSV from parse_candidates.py")
    ap.add_argument("-o", "--out")
    ap.add_argument("--distill-dir", help="holds <target>/ligands/<CCD>.smi")
    ap.add_argument("--smiles", help="override the ligand SMILES")
    ap.add_argument("--report")
    ap.add_argument("--residues",
                    help="접촉 잔기 파일 경로. 비우면 <out>.residues.tsv. "
                         "7_pocket.py가 이걸 읽어 구조 파일을 다시 읽지 않는다")
    ap.add_argument("--max-candidates", type=int, default=0)
    ap.add_argument("--no-posebusters", action="store_true",
                    help="geo_* only (PoseBusters not installed / timing)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.candidates or not args.out:
        ap.error("--candidates and -o are required")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
