#!/usr/bin/env python3
"""
Physics / chemistry features for candidate ranking (MQA / EMA).

Every other feature we have is either the generator's own confidence or a
consensus with the other candidates. Both fail the same way: when all models
make the same mistake, agreement is high and confidence is high. The features
here look at ONE structure on its own and ask whether it is physically possible
-- is the ligand geometry chemically sane, does it clash with the protein, is it
actually in a pocket -- so they can disagree with a confident consensus.

Nothing here uses the ground truth. The ligand's chemical identity comes from
the SMILES that was given to the generators as input
(<distill-dir>/<target>/ligands/<CCD>.smi), not from the experimental structure.

Two blocks of features
----------------------
pb_*   PoseBusters checks (config "dock"): sanitization, connectivity, bond
       lengths and angles, internal clash, ring/double-bond flatness, internal
       energy ratio, minimum distance to the protein, volume overlap with the
       protein. Booleans plus the numeric quantities behind them.
geo_*  computed here from coordinates: contact counts, van-der-Waals clash
       depth, buried fraction (Shrake-Rupley SASA), polar / hydrophobic /
       charged contacts, ligand compactness. These are cheap, always defined,
       and do not depend on the ligand being rebuildable as a molecule.

The geo_* block is computed even when the molecule cannot be rebuilt, so a
candidate is never silently dropped; phys_skip_reason says what failed.

The schema is FIXED: every run writes the same columns in the same order, so
per-target files can be concatenated safely.

Usage
-----
    python physics_features.py --candidates full/cand/<target>.csv \\
        -o full/phys/<target>.csv --distill-dir .../distill_results \\
        --report full/phys/<target>.report.json
    python physics_features.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_candidates import read_atom_site  # noqa: E402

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
            + ["pb_n_checks", "pb_n_passed", "pb_all_passed"])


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

    report["skip_reasons"] = dict(report["skip_reasons"])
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
