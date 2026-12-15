#!/usr/bin/env python3
"""
PLINDER 형식의 추론 결과 디렉터리를 후보 표 하나로 정리한다.

기대하는 구조 (타겟 하나):

    <target_dir>/
      manifest.json
      target.fasta
      results/<ligand_id>/<variant>/<model>/seed_<S>/sample_<X>/
          model.cif  summary.json  meta.json
          arrays/{plddt_atom,plddt_token,contact_probs}.npy
          arrays/{pae,pde}_logits.npz

모든 값을 summary.json / meta.json / model.cif에서 다시 계산한다. 상위 단계의
CSV를 그대로 믿지 않는다. 모델마다 정의가 다른 부분을 조용히 맞추지 않고,
`flag_*` 컬럼으로 드러내며 JSON 보고서에 모은다.

사용법
------
    python pipeline/1_parse_candidates.py <타겟 디렉터리> -o full/cand/<타겟>.csv \
        --arrays --decode-2d --max-seed 5 --report full/cand/<타겟>.report.json
    python pipeline/1_parse_candidates.py <디렉터리> -o out.csv --compare .../step0/index.csv
    python pipeline/1_parse_candidates.py --targets-root <타겟들의 상위 폴더> -o all.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

try:
    import numpy as np
except ImportError:  # numpy는 --arrays 를 쓸 때만 필요하다
    np = None


# --------------------------------------------------------------------------
# mmCIF: _atom_site 루프만 읽는 최소 판독기 (외부 라이브러리 없음)
# --------------------------------------------------------------------------

def _split_cif_line(line):
    """mmCIF 데이터 한 줄을 쪼갠다. 작은따옴표·큰따옴표로 묶인 토큰을 지킨다."""
    toks, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c in " \t":
            i += 1
            continue
        if c == "'" or c == '"':
            quote = c
            i += 1
            start = i
            while i < n:
                if line[i] == quote and (i + 1 >= n or line[i + 1] in " \t"):
                    break
                i += 1
            toks.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and line[i] not in " \t":
                i += 1
            toks.append(line[start:i])
    return toks


def read_atom_site(cif_path):
    """mmCIF 파일의 _atom_site 루프를 (컬럼 이름, 행 목록)으로 돌려준다."""
    lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()

    hdr_start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("_atom_site."):
            hdr_start = i
            break
    if hdr_start is None:
        return [], []

    cols, i = [], hdr_start
    while i < len(lines) and lines[i].strip().startswith("_atom_site."):
        cols.append(lines[i].strip().split(".", 1)[1])
        i += 1

    rows = []
    for line in lines[i:]:
        s = line.strip()
        if not s or s.startswith("#"):
            if rows:
                break
            continue
        if s.startswith("loop_") or s.startswith("data_") or s.startswith("_"):
            break
        toks = _split_cif_line(s)
        if len(toks) == len(cols):
            rows.append(toks)
    return cols, rows


def _f(x):
    """CIF/JSON 값을 실수로 바꾼다. '.', '?', '', None은 NaN으로 본다."""
    if x is None:
        return float("nan")
    if isinstance(x, bool):
        return float("nan")
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s in (".", "?", "", "None"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _mean(vals):
    vals = [v for v in vals if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")


# --------------------------------------------------------------------------
# model.cif에서 뽑는 구조 정보
# --------------------------------------------------------------------------

def structure_summary(cif_path, chain_break_cut=4.5):
    """예측 구조에서 외부 도구 없이 싸게 뽑아내는 기본 정보.

    주의: 이 파일들의 B_iso_or_equiv 칸에는 결정학의 B-factor가 아니라 원자별
    pLDDT가 들어 있다. 컬럼 이름을 `cif_bfac_*`로 두어 다른 척하지 않는다.
    """
    cols, rows = read_atom_site(cif_path)
    if not cols:
        return {"cif_parse_ok": False}

    idx = {c: i for i, c in enumerate(cols)}

    def col(row, name, default=""):
        j = idx.get(name)
        return row[j] if j is not None else default

    prot_chains, lig_chains = OrderedDict(), OrderedDict()
    prot_res, lig_entities = OrderedDict(), OrderedDict()
    lig_comps = Counter()
    prot_b, lig_b = [], []
    lig_xyz = []
    ca_by_chain = defaultdict(list)
    n_prot_atoms = n_lig_atoms = 0

    for row in rows:
        group = col(row, "group_PDB")
        chain = col(row, "auth_asym_id") or col(row, "label_asym_id")
        comp = col(row, "label_comp_id")
        seq = col(row, "auth_seq_id") or col(row, "label_seq_id")
        atom = col(row, "label_atom_id")
        x = _f(col(row, "Cartn_x"))
        y = _f(col(row, "Cartn_y"))
        z = _f(col(row, "Cartn_z"))
        b = _f(col(row, "B_iso_or_equiv"))

        if group == "ATOM":
            n_prot_atoms += 1
            prot_chains[chain] = True
            prot_res[(chain, seq)] = True
            prot_b.append(b)
            if atom == "CA":
                ca_by_chain[chain].append((seq, x, y, z))
        else:
            n_lig_atoms += 1
            lig_chains[chain] = True
            lig_entities[(chain, seq)] = True
            lig_comps[comp] += 1
            lig_b.append(b)
            lig_xyz.append((x, y, z))

    # 사슬 끊김: 이웃한 CA 원자 사이 거리가 기준보다 먼 곳
    n_breaks, n_ca = 0, 0
    for chain, cas in ca_by_chain.items():
        try:
            cas.sort(key=lambda t: int(t[0]))
        except ValueError:
            pass
        n_ca += len(cas)
        for a, b_ in zip(cas, cas[1:]):
            if math.dist(a[1:], b_[1:]) > chain_break_cut:
                n_breaks += 1

    # CA 기준 회전반경 (전체 뭉침 정도를 싸게 재는 점검용 feature)
    rg = float("nan")
    all_ca = [t[1:] for cas in ca_by_chain.values() for t in cas]
    if all_ca:
        cx = sum(p[0] for p in all_ca) / len(all_ca)
        cy = sum(p[1] for p in all_ca) / len(all_ca)
        cz = sum(p[2] for p in all_ca) / len(all_ca)
        rg = math.sqrt(sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2
                           for p in all_ca) / len(all_ca))

    if lig_xyz:
        lcx = sum(p[0] for p in lig_xyz) / len(lig_xyz)
        lcy = sum(p[1] for p in lig_xyz) / len(lig_xyz)
        lcz = sum(p[2] for p in lig_xyz) / len(lig_xyz)
    else:
        lcx = lcy = lcz = float("nan")

    return {
        "cif_parse_ok": True,
        "cif_n_atoms_total": n_prot_atoms + n_lig_atoms,
        "cif_n_protein_atoms": n_prot_atoms,
        "cif_n_ligand_atoms": n_lig_atoms,
        "cif_n_protein_chains": len(prot_chains),
        "cif_n_ligand_chains": len(lig_chains),
        "cif_protein_chains": "|".join(prot_chains),
        "cif_ligand_chains": "|".join(lig_chains),
        "cif_n_protein_residues": len(prot_res),
        "cif_n_ca": n_ca,
        "cif_n_ligand_copies": len(lig_entities),
        "cif_ligand_comp_ids": "|".join(sorted(lig_comps)),
        "cif_n_chain_breaks": n_breaks,
        "cif_radius_of_gyration_ca": rg,
        "cif_bfac_mean_protein": _mean(prot_b),
        "cif_bfac_mean_ligand": _mean(lig_b),
        "cif_ligand_centroid_x": lcx,
        "cif_ligand_centroid_y": lcy,
        "cif_ligand_centroid_z": lcz,
    }


# --------------------------------------------------------------------------
# summary.json에서 confidence 추출 (원값 + 사슬 단위로 다시 계산한 값)
# --------------------------------------------------------------------------

def _pair_iptm(summary, a, b):
    d = summary.get("chain_pair_iptm") or {}
    try:
        return _f(d[a][b])
    except (KeyError, TypeError):
        return float("nan")


def confidence_summary(summary, prot_chain, lig_chain):
    """생성 모델이 쓴 원값과, 모든 모델에 같은 방식으로 다시 계산한 사슬 단위 값을
    함께 낸다.

    둘 다 두는 이유: 네 모델이 전역 `iptm`의 뜻을 서로 다르게 쓴다(af3는 거기에
    단백질-리간드 쌍 값을 넣고 bt2는 아니다). `gpde`는 af3에서 척도가 뒤집혀
    있다. 원값은 잃는 정보가 없도록 남기고, 모델에 무관하게 쓸 수 있는 것은
    사슬 단위 컬럼이다.
    """
    out = OrderedDict()

    # --- 생성 모델이 쓴 그대로의 값 ---
    out["conf_ranking_score_raw"] = _f(summary.get("ranking_score"))
    out["conf_plddt_raw"] = _f(summary.get("plddt"))
    out["conf_ptm_raw"] = _f(summary.get("ptm"))
    out["conf_iptm_raw"] = _f(summary.get("iptm"))
    out["conf_gpde_raw"] = _f(summary.get("gpde"))
    out["conf_fraction_disordered_raw"] = _f(summary.get("fraction_disordered"))
    out["conf_has_clash_raw"] = summary.get("has_clash")
    out["summary_n_tokens"] = _f(summary.get("n_tokens"))
    out["summary_n_atoms"] = _f(summary.get("n_atoms"))

    chain_ptm = summary.get("chain_ptm") or {}
    chain_iptm = summary.get("chain_iptm") or {}

    # --- 사슬 단위로, 모든 생성 모델에 동일한 방식으로 계산한 값 ---
    out["conf_ptm_protein_chain"] = _f(chain_ptm.get(prot_chain))
    out["conf_ptm_ligand_chain"] = _f(chain_ptm.get(lig_chain))
    out["conf_iptm_protein_chain"] = _f(chain_iptm.get(prot_chain))
    out["conf_iptm_pair_prot_lig"] = _pair_iptm(summary, prot_chain, lig_chain)

    # MSA / 템플릿 출처 -- 후보의 품질이 여기에 좌우된다
    inputs = summary.get("inputs") or {}
    msa = (inputs.get("msa") or {}).get(prot_chain) or {}
    unpaired = msa.get("unpaired") or {}
    paired = msa.get("paired") or {}
    out["msa_unpaired_depth"] = _f(unpaired.get("depth"))
    out["msa_paired_depth"] = _f(paired.get("depth"))
    templates = (inputs.get("templates") or {}).get(prot_chain) or []
    out["n_templates"] = len(templates)
    out["n_templates_selected"] = sum(1 for t in templates if t.get("selected"))
    out["variant_reported"] = inputs.get("variant") or ""
    return out


# --------------------------------------------------------------------------
# 배열 파일에서 뽑는 선택적 feature
# --------------------------------------------------------------------------

def _expected_from_logits(npz, key, vmax, chunk=64):
    """int8_softmax로 양자화된 (N, N, B) 출력을 기댓값으로 되돌린다.

    양자화는 logit을 폭 16의 고정 구간으로 선형 변환해 저장한다. softmax는 구간
    축을 따라 상수를 더해도 값이 같으므로, 영점이 정확히 어디인지는 중요하지
    않고 부호 규약을 추측할 필요도 없다.

    다만 구간의 중심값은 **가정**이다. [0, vmax]를 B개로 균등 분할한다고 본다.
    AlphaFold3의 PAE/PDE 규약과 같다. 다른 생성 모델이 이와 다르면
    --pae-max / --pde-max 로 바꿔 줄 것.
    """
    meta = json.loads(bytes(npz["_meta"]).decode("utf8"))
    head = meta["heads"][key]
    if head.get("bin_axis", 2) != 2:
        return float("nan"), float("nan")

    raw = npz[key]
    n_bins = raw.shape[2]
    edges = np.linspace(0.0, vmax, n_bins + 1, dtype=np.float32)
    centers = (edges[:-1] + edges[1:]) / 2.0

    total = count = 0.0
    diag_total = diag_count = 0.0
    for s in range(0, raw.shape[0], chunk):
        block = raw[s:s + chunk].astype(np.float32) * head["scale"]
        block -= block.max(axis=2, keepdims=True)
        np.exp(block, out=block)
        block /= block.sum(axis=2, keepdims=True)
        ev = (block * centers).sum(axis=2)          # (chunk, N) 기댓값
        total += float(ev.sum())
        count += ev.size
        for r in range(ev.shape[0]):
            diag_total += float(ev[r, s + r])
            diag_count += 1
    mean_all = total / count if count else float("nan")
    mean_diag = diag_total / diag_count if diag_count else float("nan")
    return mean_all, mean_diag


def array_summary(sample_dir, n_prot_res, cif_n_atoms, pae_max, pde_max, decode_2d):
    """pLDDT 통계. 선택적으로 PAE/PDE 평균과 접촉면 접촉 정보까지."""
    if np is None:
        return {"arrays_present": False}

    adir = sample_dir / "arrays"
    out = OrderedDict()
    out["arrays_present"] = adir.is_dir()
    if not out["arrays_present"]:
        return out

    tok_path = adir / "plddt_token.npy"
    atom_path = adir / "plddt_atom.npy"
    tok = np.load(tok_path) if tok_path.exists() else None
    atm = np.load(atom_path) if atom_path.exists() else None

    cp_path = adir / "contact_probs.npy"
    cp = np.load(cp_path) if cp_path.exists() else None
    n_axis = int(cp.shape[0]) if cp is not None else 0

    # bt2는 plddt_atom.npy에 토큰 길이 벡터를 쓴다. 탐지만 하고 믿지 않는다
    atom_is_token_level = bool(
        atm is not None and tok is not None
        and atm.shape == tok.shape and cif_n_atoms and atm.shape[0] != cif_n_atoms)
    out["flag_plddt_atom_is_token_level"] = atom_is_token_level

    if tok is not None:
        n_tok = int(tok.shape[0])
        out["n_plddt_tokens"] = n_tok

        # 생성 모델 네 개가 plddt_token을 세 가지 배치로 쓴다. 토큰 번호가
        # 모델 간에 같은 것을 가리키려면, 이 배치가 (n_axis x n_axis) 크기의
        # PAE/contact 축과 먼저 맞아야 한다.
        #   full           - PAE 토큰마다 한 칸            (bt2)
        #   padded_lig_avg - 단백질 잔기, 그 뒤 0으로 채움, 마지막 칸에
        #                    리간드 평균                   (af3)
        #   prot_plus_lig  - 단백질 잔기 + 리간드를 하나로 뭉친 토큰 (of3, pt2)
        n_zero_tail = 0
        if n_prot_res and n_tok > n_prot_res:
            tail = tok[n_prot_res:]
            n_zero_tail = int((tail == 0).sum())
        if n_prot_res and n_tok == n_prot_res + 1:
            layout = "prot_plus_lig_avg"
        elif n_axis and n_tok == n_axis and n_zero_tail == 0:
            layout = "full"
        elif n_axis and n_tok == n_axis and n_zero_tail:
            layout = "padded_lig_avg"
        else:
            layout = "unknown"
        out["plddt_token_layout"] = layout
        out["n_plddt_token_zeros"] = int((tok == 0).sum())
        # 이 축들이 맞아야만 토큰 번호를 모델 간에 비교할 수 있다
        out["flag_plddt_token_axis_mismatch"] = bool(n_axis and n_tok != n_axis)
        out["flag_plddt_token_layout_unknown"] = layout == "unknown"

        # 배치와 무관하게 통하는 기준값. 지금까지 관찰된 모든 배치에서 단백질
        # 블록은 언제나 앞쪽 n_prot_res 칸이다
        if n_prot_res and n_tok >= n_prot_res:
            prot = tok[:n_prot_res]
            out["plddt_protein_mean"] = float(prot.mean())
            out["plddt_protein_std"] = float(prot.std())
            out["plddt_protein_min"] = float(prot.min())
            out["plddt_protein_frac_lt50"] = float((prot < 50).mean())
            out["plddt_protein_frac_lt70"] = float((prot < 70).mean())

        # 벡터 전체의 원값 통계. 0으로 채운 칸이 값을 왜곡하지 않도록 제외한다
        valid = tok[tok > 0]
        if valid.size:
            out["plddt_token_mean_nonzero"] = float(valid.mean())
            out["plddt_token_std_nonzero"] = float(valid.std())
            out["plddt_token_min_nonzero"] = float(valid.min())

    if atm is not None and not atom_is_token_level:
        out["n_plddt_atoms"] = int(atm.shape[0])
        out["plddt_atom_mean"] = float(atm.mean())
        out["plddt_atom_std"] = float(atm.std())
        out["plddt_atom_frac_lt50"] = float((atm < 50).mean())
        out["plddt_atom_frac_lt70"] = float((atm < 70).mean())

    if cp is not None:
        out["n_contact_tokens"] = n_axis
        n_lig_tok = n_axis - n_prot_res if n_prot_res else 0
        out["n_ligand_tokens_inferred"] = int(n_lig_tok)
        if 0 < n_lig_tok < n_axis:
            # 뒤쪽 n_lig_tok 개 토큰을 리간드 블록으로 본다
            iface = cp[:n_prot_res, n_prot_res:]
            out["contact_iface_mean"] = float(iface.mean())
            out["contact_iface_max"] = float(iface.max())
            out["contact_iface_n_gt05"] = int((iface > 0.5).sum())

    if decode_2d:
        for key, fname, vmax in (("pae", "pae_logits.npz", pae_max),
                                 ("pde", "pde_logits.npz", pde_max)):
            p = adir / fname
            if not p.exists():
                continue
            with np.load(p) as z:
                mean_all, mean_diag = _expected_from_logits(z, key, vmax)
            out[key + "_mean"] = mean_all
            out[key + "_mean_diag"] = mean_diag
    return out


# --------------------------------------------------------------------------
# 타겟 하나를 훑기
# --------------------------------------------------------------------------

SEED_RE = re.compile(r"^seed_(\d+)$")
SAMPLE_RE = re.compile(r"^sample_(\d+)$")


def parse_target(target_dir, want_arrays, pae_max, pde_max, decode_2d, report,
                 max_seed=None):
    manifest_path = target_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    target_id = manifest.get("system_id") or re.sub(r"^\(infer\)", "", target_dir.name)

    fasta_len = 0
    fasta_path = target_dir / "target.fasta"
    if fasta_path.exists():
        fasta_len = sum(len(l.strip()) for l in fasta_path.read_text().splitlines()
                        if not l.startswith(">"))

    declared_copies = None
    try:
        declared_copies = int(float(manifest.get("ligand_copies")))
    except (TypeError, ValueError):
        pass

    results_root = target_dir / "results"
    if not results_root.is_dir():
        report["errors"].append("%s: no results/ directory" % target_dir.name)
        return []

    rows = []
    for lig_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        for variant_dir in sorted(p for p in lig_dir.iterdir() if p.is_dir()):
            for model_dir in sorted(p for p in variant_dir.iterdir() if p.is_dir()):
                for seed_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
                    m = SEED_RE.match(seed_dir.name)
                    if not m:
                        continue
                    # 팀 label은 --max-seed 5로 채점됐다. 그 이상의 seed는 label이
                    # 없고, 그대로 두면 이 타겟의 합의도 계산에 쓰이는 후보 집합도
                    # 달라진다
                    if max_seed is not None and int(m.group(1)) > max_seed:
                        n_skip = sum(1 for p in seed_dir.iterdir()
                                     if p.is_dir() and SAMPLE_RE.match(p.name))
                        key = "%s|%s" % (target_id, model_dir.name)
                        report.setdefault("seeds_skipped", {})
                        report["seeds_skipped"][key] = (
                            report["seeds_skipped"].get(key, 0) + n_skip)
                        continue
                    for sample_dir in sorted(p for p in seed_dir.iterdir() if p.is_dir()):
                        ms = SAMPLE_RE.match(sample_dir.name)
                        if not ms:
                            continue
                        rows.append(parse_sample(
                            sample_dir, target_id, lig_dir.name, variant_dir.name,
                            model_dir.name, int(m.group(1)), int(ms.group(1)),
                            manifest, declared_copies, fasta_len, want_arrays,
                            pae_max, pde_max, decode_2d, report))
    return rows


def parse_sample(sample_dir, target_id, ligand_id, variant, model, seed, sample,
                 manifest, declared_copies, fasta_len, want_arrays, pae_max,
                 pde_max, decode_2d, report):
    row = OrderedDict()
    row["candidate_id"] = "%s|%s|%s|%s|s%d|x%d" % (
        target_id, ligand_id, variant, model, seed, sample)
    row["target_id"] = target_id
    row["pdb_id"] = manifest.get("entry_pdb_id", "")
    row["ligand_id"] = ligand_id
    row["ligand_ccd"] = manifest.get("ligand_ccd", "")
    row["variant"] = variant
    row["model"] = model
    row["seed"] = seed
    row["sample"] = sample

    summary_path = sample_dir / "summary.json"
    meta_path = sample_dir / "meta.json"
    cif_path = sample_dir / "model.cif"

    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if not summary_path.exists():
        report["errors"].append("%s: summary.json missing" % row["candidate_id"])

    row["native_sample_idx"] = meta.get("native_sample_idx", "")
    row["writer"] = meta.get("writer", "")
    row["job_id"] = meta.get("job_id", "")
    row["cif_path"] = str(cif_path)

    struct = structure_summary(cif_path) if cif_path.exists() else {"cif_parse_ok": False}
    if not struct.get("cif_parse_ok"):
        report["errors"].append("%s: model.cif missing or unparsable" % row["candidate_id"])

    prot_chain = (struct.get("cif_protein_chains") or "").split("|")[0]
    lig_chain = (struct.get("cif_ligand_chains") or "").split("|")[0]
    row["protein_chain"] = prot_chain
    row["ligand_chain"] = lig_chain

    row.update(confidence_summary(summary, prot_chain, lig_chain))
    row.update(struct)

    # ---- 일관성 flag: 불일치를 드러내고, 덮지 않는다 ----
    n_atoms_sum = row.get("summary_n_atoms", float("nan"))
    cif_atoms = struct.get("cif_n_atoms_total")
    row["flag_n_atoms_mismatch"] = bool(
        cif_atoms is not None and not math.isnan(n_atoms_sum)
        and int(n_atoms_sum) != int(cif_atoms))
    row["flag_has_clash_missing"] = summary.get("has_clash") is None
    # gpde의 부호 규약은 행이 아니라 모델의 성질이다. 여기서 임계값으로
    # 자르지 않고 build_report()에서 확인한다.
    row["flag_iptm_global_ne_pair"] = bool(
        not math.isnan(row["conf_iptm_raw"])
        and not math.isnan(row["conf_iptm_pair_prot_lig"])
        and abs(row["conf_iptm_raw"] - row["conf_iptm_pair_prot_lig"]) > 1e-6)
    row["flag_ligand_copies_mismatch"] = bool(
        declared_copies is not None
        and struct.get("cif_n_ligand_copies") is not None
        and declared_copies != struct.get("cif_n_ligand_copies"))
    row["flag_residue_count_ne_fasta"] = bool(
        fasta_len and struct.get("cif_n_protein_residues") not in (None, fasta_len))
    row["manifest_ligand_copies"] = declared_copies if declared_copies is not None else ""
    row["fasta_len"] = fasta_len

    if want_arrays:
        row.update(array_summary(
            sample_dir,
            n_prot_res=struct.get("cif_n_protein_residues") or 0,
            cif_n_atoms=cif_atoms or 0,
            pae_max=pae_max, pde_max=pde_max, decode_2d=decode_2d))
    return row


# --------------------------------------------------------------------------
# 보고서 + 상위 index.csv와의 선택적 대조
# --------------------------------------------------------------------------

def build_report(rows, report):
    report["n_candidates"] = len(rows)
    report["per_model_counts"] = dict(Counter(r["model"] for r in rows))
    report["per_target_counts"] = dict(Counter(r["target_id"] for r in rows))

    models = sorted({r["model"] for r in rows})
    flags = [c for c in (rows[0] if rows else {}) if c.startswith("flag_")]
    report["flags_total"] = {f: sum(1 for r in rows if r.get(f)) for f in flags}
    report["flags_by_model"] = {
        f: {m: sum(1 for r in rows if r["model"] == m and r.get(f)) for m in models}
        for f in flags
    }

    def rng(model, colname):
        v = [r[colname] for r in rows
             if r["model"] == model and isinstance(r.get(colname), float)
             and not math.isnan(r[colname])]
        return [round(min(v), 4), round(max(v), 4)] if v else None

    cols = ("conf_ranking_score_raw", "conf_plddt_raw", "conf_ptm_raw",
            "conf_iptm_raw", "conf_iptm_pair_prot_lig", "conf_gpde_raw")
    report["confidence_ranges"] = {
        m: {c: rng(m, c) for c in cols} for m in models}

    # gpde 부호 규약: 모델의 성질이다. 모델마다 중앙값을 보고하고 튀는 것의
    # 이름을 적을 뿐, 조용히 부호를 뒤집지 않는다.
    medians = {}
    for m in models:
        v = [r["conf_gpde_raw"] for r in rows
             if r["model"] == m and isinstance(r.get("conf_gpde_raw"), float)
             and not math.isnan(r["conf_gpde_raw"])]
        if v:
            medians[m] = round(statistics.median(v), 4)
    report["gpde_median_by_model"] = medians
    if len(medians) > 1:
        overall = statistics.median(medians.values())
        outliers = [m for m, v in medians.items()
                    if (v > 0.5) != (overall > 0.5)]
        report["gpde_convention_outliers"] = outliers
        if outliers:
            report.setdefault("warnings", []).append(
                "gpde appears to use an inverted convention for %s "
                "(medians: %s). Do NOT feed conf_gpde_raw across models without "
                "resolving this." % (", ".join(outliers), medians))

    # 실제로 관찰된 plddt_token 배치를 모델별로 정리
    if any("plddt_token_layout" in r for r in rows):
        report["plddt_token_layout_by_model"] = {
            m: dict(Counter(r.get("plddt_token_layout", "")
                            for r in rows if r["model"] == m))
            for m in models}
    return report


COMPARE_MAP = {
    "ranking_score": "conf_ranking_score_raw",
    "plddt": "conf_plddt_raw",
    "iptm": "conf_iptm_raw",
    "ptm": "conf_ptm_raw",
    "gpde": "conf_gpde_raw",
    "iptm_ligand": "conf_iptm_pair_prot_lig",
}


def compare_index(rows, index_csv, tol=1e-6):
    """이 파싱 결과를 상위 단계의 index.csv와 행 단위로 대조한다."""
    ours = {(r["target_id"], r["model"], int(r["seed"]), int(r["sample"])): r
            for r in rows}
    result = {"index_csv": str(index_csv), "n_index_rows": 0,
              "missing_in_ours": [], "missing_in_index": [], "mismatches": []}
    seen = set()
    with index_csv.open(newline="", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            result["n_index_rows"] += 1
            key = (rec["target_id"], rec["model"], int(rec["seed"]), int(rec["sample"]))
            seen.add(key)
            mine = ours.get(key)
            if mine is None:
                result["missing_in_ours"].append("|".join(map(str, key)))
                continue
            for their_col, our_col in COMPARE_MAP.items():
                if their_col not in rec:
                    continue
                theirs = _f(rec[their_col])
                mine_v = _f(mine.get(our_col))
                if math.isnan(theirs) and math.isnan(mine_v):
                    continue
                if math.isnan(theirs) or math.isnan(mine_v) or abs(theirs - mine_v) > tol:
                    result["mismatches"].append({
                        "candidate": "|".join(map(str, key)),
                        "column": their_col,
                        "index_csv": rec[their_col],
                        "parsed": mine_v})
    result["missing_in_index"] = ["|".join(map(str, k)) for k in ours if k not in seen]
    result["n_mismatches"] = len(result["mismatches"])
    return result


# --------------------------------------------------------------------------
# 명령줄
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target_dir", nargs="*", type=Path,
                    help="추론 결과 타겟 디렉터리 (하나 이상)")
    ap.add_argument("--targets-root", type=Path,
                    help="상위 디렉터리. results/ 를 가진 하위 폴더를 전부 타겟으로 본다")
    ap.add_argument("-o", "--out", type=Path, default=Path("candidates.csv"))
    ap.add_argument("--report", type=Path, help="점검 보고서를 이 경로에 JSON으로 쓴다")
    ap.add_argument("--arrays", action="store_true",
                    help="arrays/ 에서 pLDDT·접촉 feature를 추가한다 (numpy 필요)")
    ap.add_argument("--decode-2d", action="store_true",
                    help="--arrays 와 함께 쓰면 pae/pde logit도 복원한다 (느림)")
    ap.add_argument("--pae-max", type=float, default=32.0,
                    help="PAE 구간의 상한(A). **가정**이며 AF3 기본값")
    ap.add_argument("--pde-max", type=float, default=32.0,
                    help="PDE 구간의 상한(A). **가정**이며 AF3 기본값")
    ap.add_argument("--max-seed", type=int, default=None,
                    help="N이 이 값보다 큰 seed_N 폴더를 건너뛴다 "
                         "(팀 label은 --max-seed 5 기준). 기본값은 제한 없음")
    ap.add_argument("--compare", type=Path,
                    help="상위 단계의 step0/index.csv와 값을 대조한다")
    args = ap.parse_args(argv)

    targets = list(args.target_dir)
    if args.targets_root:
        targets += [p for p in sorted(args.targets_root.iterdir())
                    if p.is_dir() and (p / "results").is_dir()]
    if not targets:
        ap.error("no target directory given (pass paths or --targets-root)")
    if args.arrays and np is None:
        ap.error("--arrays requires numpy")

    report = {"errors": [], "targets": [str(t) for t in targets], "assumptions": []}
    report["assumptions"].append(
        "gpde is reported RAW and never converted. Per-model medians and any "
        "inverted-convention models are listed under gpde_median_by_model / "
        "gpde_convention_outliers.")
    report["assumptions"].append(
        "Ligand token block assumed to be the trailing tokens of the PAE/contact axis.")
    if args.arrays and args.decode_2d:
        report["assumptions"].append(
            "PAE/PDE expected values assume uniform bins over [0, %g] / [0, %g] A. "
            "Verify per generator before using as features."
            % (args.pae_max, args.pde_max))

    rows = []
    for t in targets:
        if not t.is_dir():
            report["errors"].append("%s: not a directory" % t)
            continue
        rows += parse_target(t, args.arrays, args.pae_max, args.pde_max,
                             args.decode_2d, report, max_seed=args.max_seed)

    if not rows:
        print("no candidates parsed", file=sys.stderr)
        return 1

    fieldnames = list(OrderedDict((k, None) for r in rows for k in r))
    if args.out.parent != Path(""):
        args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    build_report(rows, report)
    report["max_seed"] = args.max_seed
    if args.compare:
        report["compare"] = compare_index(rows, args.compare)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("wrote %d candidates x %d columns -> %s"
          % (len(rows), len(fieldnames), args.out))
    print("per-model:", report["per_model_counts"])
    if report.get("seeds_skipped"):
        print("seeds > %d skipped: %d candidates across %d target/model pairs"
              % (args.max_seed, sum(report["seeds_skipped"].values()),
                 len(report["seeds_skipped"])))
    fired = {k: v for k, v in report["flags_total"].items() if v}
    print("flags fired:", fired if fired else "none")
    if report["errors"]:
        print("errors: %d (see report)" % len(report["errors"]), file=sys.stderr)
    if args.compare:
        c = report["compare"]
        print("compare vs %s: %d rows, %d value mismatches, %d missing here, "
              "%d extra here" % (args.compare.name, c["n_index_rows"],
                                 c["n_mismatches"], len(c["missing_in_ours"]),
                                 len(c["missing_in_index"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
