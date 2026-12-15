#!/usr/bin/env python3
"""표준 도구 대조(46). 42번(타당성)·43번(상호작용)의 직접 구현을 PoseBusters·ProLIF 와 표본에서 비교합니다.

**왜** (45번 first, 2026-11-11)

    타당성 8개·상호작용 8개가 재선별에서 0개 통과했습니다. 이유가 둘 중 무엇인지 지금은 모릅니다.
      (가) 그 정보가 affinity 위에 보탤 게 없다
      (나) 직접 구현이 표준 도구보다 못해 신호를 놓쳤다
    "없다"는 결론은 표준 도구로 내야 믿을 수 있습니다. 전체 재추출(수백 CPU-시간) 전에
    표본 20 시스템(2,000 pose)에서 두 도구를 돌려 제 값과 비교합니다.
      상관 높음  -> 직접 구현 ≈ 표준 도구. 결론이 서고 재추출 불필요
      상관 낮음  -> 그 계열만 표준 도구로 전체 재추출

**두 단계** — 로컬에 두 도구가 없어 출력 형식을 못 봤습니다.
    --probe   시스템 2개. 두 도구가 내는 열 이름·값을 그대로 찍는다. 대조 표를 맞추기 위한 것
    (본실행)  시스템 20개. 열 대응표(TOOL_MAP)에 따라 쌍별 Spearman 상관·일치율

**입력은 41~43번과 같습니다** — 06 매핑으로 템플릿 순서 좌표. 단백질은 gemmi 로 리간드 체인을
    뺀 PDB 를 써서 두 도구에 넘깁니다. ProLIF 는 단백질 수소가 필요해 RDKit AddHs 로 붙입니다
    (PDBFixer 가 있으면 --protonate pdbfixer).

**GT 를 쓰지 않습니다.** 표본은 4,603 시스템에서 고르게 솎습니다(41번 select_systems).

**세 번째 단계 — 전체 생산** (2026-11-11, 본 대조 294498 뒤)
    시스템 내 rho 가 pose 에너지 0.62 · 각도 0.62 · H-bond 받개 0.47 · strain 0.66 으로 0.7 을
    못 넘었습니다. 직접 구현은 "같은 종류"를 재지만 같은 pose 순위를 주지 않습니다. 그래서
    두 도구의 값을 전체 pose 에서 뽑아 **새 feature 묶음으로 더합니다**(직접 구현은 지우지 않음).
    41~43번과 같은 샤드 배열입니다.
      --shard-index K --num-shards N   시스템을 N 등분해 K 번째를 계산. 체크포인트(.done) 로 재개
      --merge                          샤드를 합쳐 tool_features.parquet 와 보고서를 씀
    pose 당 PoseBusters ≈0.6s, ProLIF ≈3.8s (표본 측정). 전체 ≈38만 pose, 200 샤드 × 64 동시.

**0.2.2 / 0.2.3 — 294820 교훈** (2026-11-12, 200 샤드 중 109개가 8시간 제한에 걸림)
    정상 샤드는 2.3시간(샤드 12: 2,300 pose, pose 당 3.7s)인데, 죽은 샤드는 8시간에 시스템 2개도
    못 끝냈습니다. 원인은 둘이었습니다.
      (가) 수용체가 거대(1aon GroEL 전체 조립체): openbabel 양성자화·ProLIF 가 단백질 크기에 비례
           -> 0.2.2: 리간드 중원자 12Å 안 잔기만 남김(--crop-radius), 시스템 단위 체크포인트
      (나) 수용체 5천 원자(1yyz)인데 pose 하나의 ProLIF 단계가 5시간 넘게 멈춤
           -> 0.2.3: 두 도구 호출을 fork 한 자식에서 돌리고 제한 시간을 넘기면 SIGKILL
              (--pb-timeout 120s, --pl-timeout 300s). 그 pose 는 해당 도구만 결측(pb_error/pl_error
              = timeout). 한 시스템에서 연속 --timeout-streak(3) pose 가 시간 초과면 남은 pose 는
              skipped(error_message = timeout_streak). 그래서 어떤 시스템도 샤드를 통째로 잡지 못합니다.

출력: out/toolcheck/46_run_toolcheck[_TAG]/  (shards/ 아래 샤드, 병합본은 같은 폴더)
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import time
import traceback

# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
# 등록표가 없는 단독 사본에서는 같은 폴더의 41·42번을 직접 찾습니다(대비책).
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is not None:
    _paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
    _paths = importlib.util.module_from_spec(_paths_spec)
    _paths_spec.loader.exec_module(_paths)
    _c41_path = _paths.locate('41_consensus_features.py')
    _c42_path = _paths.locate('42_validity_features.py')
else:
    _c41_path = Path(__file__).resolve().with_name('41_consensus_features.py')
    _c42_path = Path(__file__).resolve().with_name('42_validity_features.py')
    for _p in (_c41_path, _c42_path):
        if not _p.is_file():
            raise RuntimeError(f'common/paths.py 도, 같은 폴더의 {_p.name} 도 없습니다.')

_spec = importlib.util.spec_from_file_location('consensus_support', _c41_path)
c41 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c41)
_spec42 = importlib.util.spec_from_file_location('validity_support', _c42_path)
c42 = importlib.util.module_from_spec(_spec42)
_spec42.loader.exec_module(c42)
full = c41.full
mp = c41.mp
roles = c41.roles
audit = c41.audit
helper = c41.helper

VERSION = 'toolcheck_0.2.3'
OUT_KIND = 'toolcheck'
OUT_BASE = '46_run_toolcheck'
BASE = c41.BASE
DEFAULT_INDEX = c41.DEFAULT_INDEX
DEFAULT_ROLES = c41.DEFAULT_ROLES
DEFAULT_VALIDITY = BASE / 'validity' / '42_run_validity_full' / 'validity_features.parquet'
DEFAULT_INTERACTION = (BASE / 'interaction_geom' / '43_run_interaction_full'
                       / 'interaction_features.parquet')
KEYS = c41.KEYS

# ── 열 대응표 (--probe 결과를 보고 확정합니다. 없는 열은 건너뜁니다) ──────────
# 왼쪽: 우리 열. 오른쪽: 도구 출력에서 찾을 열 이름 후보들(앞에서부터 처음 있는 것).
# --probe(294433) 로 확인한 PoseBusters 0.6.5 열 이름. 값은 후보 전부와 각각 비교합니다.
POSEBUSTERS_MAP = {
    'val_aromatic_flat_max': ('aromatic_ring_maximum_distance_from_plane',),
    'val_double_bond_flat_max': ('double_bond_maximum_distance_from_plane',),
    'val_energy_pose': ('mol_pred_energy',),                       # 둘 다 MMFF, 수소 포함
    'val_strain_energy_log1p': ('energy_ratio',),                  # 우리는 차, 저쪽은 비 — 단조 기대
    'val_angle_dev_rms': ('most_extreme_relative_angle', 'number_outlier_angles'),
    'val_nonbond_min_ratio': ('shortest_noncovalent_relative_distance',),   # 정의 동일
    'val_vdw_overlap_frac': ('volume_overlap_protein', 'num_pairwise_clashes_protein',
                             'most_extreme_relative_distance_protein'),
    'val_bond_viol_frac': ('longest_bond_relative_length', 'shortest_bond_relative_length'),
    # val_stereo_mismatch: PoseBusters 는 mol_true 가 있어야 입체를 보므로 비교 불가 (기록만)
}
POSEBUSTERS_BOOL = ('bond_lengths', 'bond_angles', 'internal_steric_clash',
                    'aromatic_ring_flatness', 'double_bond_flatness', 'internal_energy',
                    'volume_overlap_with_protein', 'minimum_distance_to_protein',
                    'tetrahedral_chirality', 'double_bond_stereochemistry')
PROLIF_MAP = {
    'int_hbond_count': ('HBDonor', 'HBAcceptor'),
    'int_hbond_lig_donor_count': ('HBDonor',),
    'int_hbond_lig_acceptor_count': ('HBAcceptor',),
    'int_pi_stack_count': ('PiStacking',),
    'int_cation_pi_count': ('CationPi', 'PiCation'),
    'int_halogen_bond_count': ('XBDonor',),
    'int_metal_coord_count': ('MetalAcceptor',),
}
PROLIF_INTERACTIONS = ['HBDonor', 'HBAcceptor', 'PiStacking', 'CationPi', 'PiCation',
                       'XBDonor', 'MetalAcceptor', 'Hydrophobic']

# ── 전체 생산에서 feature 로 남길 도구 열 (본 대조 294498 의 112열에서 pose 마다 달라지는 것만) ──
# 보조인자·물 관련 열은 수용체 PDB 에 그것이 없어 전부 비어 있었으므로 제외합니다.
# ensemble_avg_energy 는 리간드당 상수(시스템 내 상수)라 제외합니다.
PB_NUMERIC = (
    'aromatic_ring_maximum_distance_from_plane', 'double_bond_maximum_distance_from_plane',
    'non-aromatic_ring_maximum_distance_from_plane',
    'mol_pred_energy', 'energy_ratio',
    'longest_bond_relative_length', 'shortest_bond_relative_length',
    'number_long_outlier_bonds', 'number_short_outlier_bonds',
    'most_extreme_relative_angle', 'number_outlier_angles',
    'shortest_noncovalent_relative_distance', 'number_clashes',
    'smallest_distance_protein', 'most_extreme_relative_distance_protein',
    'num_pairwise_clashes_protein', 'volume_overlap_protein',
)
# 통과/실패 검사는 0/1 로. 합계(pb_pass_count)도 같이 둡니다.
PB_CHECKS = (
    'bond_lengths', 'bond_angles', 'internal_steric_clash', 'aromatic_ring_flatness',
    'double_bond_flatness', 'internal_energy', 'volume_overlap_with_protein',
    'minimum_distance_to_protein', 'protein-ligand_maximum_distance',
)


def feature_name(prefix, col):
    return f"{prefix}_{col.replace('-', '_')}"


PB_FEATURES = tuple(feature_name('pb', c) for c in PB_NUMERIC) + \
              tuple(feature_name('pbchk', c) for c in PB_CHECKS) + ('pb_pass_count',)
PL_FEATURES = tuple(f'pl_{c}' for c in PROLIF_INTERACTIONS) + ('pl_total',)
TOOL_FEATURES = PB_FEATURES + PL_FEATURES


def feature_row(row):
    """process_system 이 낸 원시 행(pb::·pl:: 열)에서 feature 열만 뽑아 키·상태와 함께 돌려줍니다."""
    import math
    out = {k: row.get(k) for k in (*KEYS, 'pose_id', 'status', 'pb_ok', 'pb_error', 'pl_ok', 'pl_error',
                                   'error_message', 'receptor_cropped', 'receptor_atoms')}
    if row.get('pb_ok'):
        for c in PB_NUMERIC:
            v = row.get(f'pb::{c}')
            try:
                v = float(v)
                out[feature_name('pb', c)] = v if math.isfinite(v) else None
            except (TypeError, ValueError):
                out[feature_name('pb', c)] = None
        passed = 0
        for c in PB_CHECKS:
            v = row.get(f'pb::{c}')
            flag = (None if v is None or (isinstance(v, float) and math.isnan(v)) else int(bool(v)))
            out[feature_name('pbchk', c)] = flag
            passed += (flag or 0)
        out['pb_pass_count'] = passed
    if row.get('pl_ok'):
        total = 0
        for c in PROLIF_INTERACTIONS:
            v = row.get(f'pl::{c}')
            v = int(v) if v is not None else 0
            out[f'pl_{c}'] = v
            total += v
        out['pl_total'] = total
    return out


def specification():
    return {
        'version': VERSION,
        'posebusters': {'config': 'dock', 'mol_true': None, 'features': list(PB_FEATURES),
                        'note': 'pb_* 는 full_report 수치 열, pbchk_* 는 통과 검사 0/1, pb_pass_count 는 그 합.'},
        'prolif': {'interactions': list(PROLIF_INTERACTIONS), 'count': True,
                   'protein_hydrogens': 'openbabel pH 7.4 (기본)', 'features': list(PL_FEATURES),
                   'note': 'pl_* 는 리간드-잔기 쌍 수(count=True). pl_total 은 8종 합.'},
        'ligand': '06 매핑으로 템플릿 순서 좌표 + RDKit 수소(좌표 최적화)',
        'receptor': 'gemmi 로 리간드 잔기를 뺀 PDB. 0.2.2 부터 기본 12Å 포켓만(--crop-radius). '
                    '그 전에 끝난 샤드는 전체 단백질 — 두 도구가 보는 값은 전부 6Å 안이라 같음',
        'timeouts': '0.2.3 부터 도구 호출마다 fork 자식 + 제한 시간(PoseBusters 120s, ProLIF 300s). '
                    '초과한 pose 는 그 도구 값만 결측(pb_error/pl_error = timeout). '
                    '한 시스템에서 연속 3 pose 초과면 남은 pose 는 skipped(timeout_streak)',
        'labels_used': False,
    }


def rankdata(v):
    """동점은 평균 순위. scipy 없이 Spearman 을 내기 위한 것(294436 이 여기서 죽었음)."""
    import numpy as np
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(v, kind='mergesort')
    ranks = np.empty(v.size, dtype=np.float64)
    sv = v[order]
    i = 0
    while i < v.size:
        j = i
        while j + 1 < v.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def within_system_spearman(system_ids, x, y, min_poses=10):
    """시스템별 Spearman 의 평균·중앙·최소. 우리 feature 는 시스템 안에서만 쓰이므로 이것이 판정 기준.

    한쪽이 시스템 안에서 상수이면(예: 도구가 전부 0) rho 를 낼 수 없어 따로 셉니다.
    """
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sids = np.asarray(system_ids).astype(str)
    rhos, constant = [], 0
    for sid in np.unique(sids):
        m = (sids == sid) & np.isfinite(x) & np.isfinite(y)
        if m.sum() < min_poses:
            continue
        if x[m].std() == 0 or y[m].std() == 0:
            constant += 1
            continue
        rho, _ = spearman(x[m], y[m])
        if rho is not None:
            rhos.append(rho)
    if not rhos:
        return {'mean': None, 'median': None, 'min': None, 'systems': 0, 'constant': constant}
    return {'mean': round(float(np.mean(rhos)), 3), 'median': round(float(np.median(rhos)), 3),
            'min': round(float(np.min(rhos)), 3), 'systems': len(rhos), 'constant': constant}


def spearman(x, y):
    import numpy as np
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return None, int(ok.sum())
    rx = rankdata(x[ok]); ry = rankdata(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return None, int(ok.sum())
    return float(np.corrcoef(rx, ry)[0, 1]), int(ok.sum())


# ── 구조 쓰기 ────────────────────────────────────────────────────────────────
CROP_MIN_ATOMS = 50   # 자른 뒤 원자가 이보다 적으면(리간드가 단백질에서 멀리 떨어짐) 자르지 않고 전체를 씁니다


def write_receptor_pdb(cif_path, ligand_chain, ligand_comp, out_path, ligand_xyz=None, crop_radius=0.0):
    """gemmi 로 CIF 를 읽어 리간드 잔기를 빼고 PDB 로 씁니다(수용체·물·금속은 남김).

    crop_radius > 0 이면 리간드 중원자에서 그 거리 안에 원자가 하나라도 있는 잔기만 남깁니다.
    두 도구가 보는 것은 전부 리간드 근처(ProLIF 상호작용 ≤6Å, PoseBusters 충돌·최소거리)라
    12Å 로 잘라도 값이 같고, ProLIF 시간은 단백질 크기에 비례하므로 큰 단백질에서 크게 줄어듭니다
    (294820 에서 샤드 다수가 8시간 제한에 걸린 원인). 자른 결과가 CROP_MIN_ATOMS 미만이면
    전체를 씁니다. 돌려주는 값은 (자름 여부, 남긴 원자 수).
    """
    import gemmi
    import numpy as np
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    for model in st:
        for chain in model:
            keep = [i for i, res in enumerate(chain)
                    if not (chain.name == ligand_chain and res.name == ligand_comp)]
            for i in sorted(set(range(len(chain))) - set(keep), reverse=True):
                del chain[i]
    cropped, n_atoms = False, None
    if crop_radius and ligand_xyz is not None and len(ligand_xyz):
        lig = np.asarray(ligand_xyz, dtype=np.float64)
        r2 = float(crop_radius) ** 2
        drop_total, kept_atoms = 0, 0
        plan = []
        for model in st:
            for chain in model:
                drop = []
                for i, res in enumerate(chain):
                    xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res], dtype=np.float64)
                    if xyz.size == 0:
                        drop.append(i); continue
                    d2 = ((xyz[:, None, :] - lig[None, :, :]) ** 2).sum(axis=2).min()
                    if d2 > r2:
                        drop.append(i)
                    else:
                        kept_atoms += len(xyz)
                plan.append((chain, drop))
                drop_total += len(drop)
        if kept_atoms >= CROP_MIN_ATOMS:
            for chain, drop in plan:
                for i in sorted(drop, reverse=True):
                    del chain[i]
            cropped, n_atoms = True, kept_atoms
    st.write_pdb(str(out_path))
    return cropped, n_atoms


def ligand_mol_with_h(template_mol, xyz):
    """템플릿 + 관찰 좌표 → 수소 붙인 RDKit 분자(42번과 같은 절차)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = c42.with_conformer(template_mol, xyz)
    molh = Chem.AddHs(mol, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(molh)
    if props is not None:
        ff = AllChem.MMFFGetMoleculeForceField(molh, props)
        for a in molh.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.AddFixedPoint(a.GetIdx())
        ff.Minimize(maxIts=100)
    return mol, molh


def protein_mol_with_h(pdb_path, method):
    """단백질 PDB 에 수소를 붙여 RDKit 분자로. 잔기 정보를 수소에도 복사합니다(ProLIF 요구)."""
    from rdkit import Chem
    if method == 'openbabel':
        # 서버에 openbabel 3.1.1 이 있습니다. pH 7.4 양성자화로 수소를 붙여 PDB 로 다시 씁니다.
        from openbabel import pybel
        mol = next(pybel.readfile('pdb', str(pdb_path)))
        mol.OBMol.AddHydrogens(False, True, 7.4)
        fixed = Path(str(pdb_path).replace('.pdb', '_h.pdb'))
        mol.write('pdb', str(fixed), overwrite=True)
        m = Chem.MolFromPDBFile(str(fixed), removeHs=False, sanitize=False)
        if m is None:
            raise ValueError('protonated_pdb_unreadable')
        try:
            Chem.SanitizeMol(m)
        except Exception:
            pass
        return m
    if method == 'pdbfixer':
        from pdbfixer import PDBFixer
        from openmm.app import PDBFile
        fixer = PDBFixer(filename=str(pdb_path))
        fixer.findMissingResidues(); fixer.findMissingAtoms(); fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)
        fixed = Path(str(pdb_path).replace('.pdb', '_h.pdb'))
        with fixed.open('w') as fh:
            PDBFile.writeFile(fixer.topology, fixer.positions, fh)
        return Chem.MolFromPDBFile(str(fixed), removeHs=False, sanitize=False)
    m = Chem.MolFromPDBFile(str(pdb_path), removeHs=False, sanitize=False)
    if m is None:
        raise ValueError('protein_pdb_unreadable')
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    mh = Chem.AddHs(m, addCoords=True)
    for a in mh.GetAtoms():
        if a.GetAtomicNum() == 1 and a.GetPDBResidueInfo() is None:
            nb = a.GetNeighbors()[0]
            info = nb.GetPDBResidueInfo()
            if info is not None:
                ri = Chem.AtomPDBResidueInfo()
                ri.SetResidueName(info.GetResidueName()); ri.SetResidueNumber(info.GetResidueNumber())
                ri.SetChainId(info.GetChainId()); ri.SetName(' H  '); ri.SetIsHeteroAtom(info.GetIsHeteroAtom())
                a.SetMonomerInfo(ri)
    return mh


# ── 시간 제한 ────────────────────────────────────────────────────────────────
def call_with_limit(fn, limit_s, *fargs):
    """fn(*fargs) 를 fork 한 자식에서 돌리고 limit_s 안에 안 끝나면 죽입니다.

    PoseBusters·ProLIF 는 C++ 안에서 오래 돌 수 있어 signal.alarm 으로는 끊지 못합니다(294820 에서
    pose 하나가 5시간 넘게 멈춤). 자식을 SIGKILL 하는 것만이 확실합니다. fork 라 import 를 다시
    하지 않고 메모리는 copy-on-write 라 비용은 pose 당 수십 ms 입니다. 결과는 파이프로 받습니다.
    돌려주는 값: ('ok', 결과) | ('error', 메시지) | ('timeout', None). limit_s 가 0 이면 그냥 부릅니다.
    """
    if not limit_s or limit_s <= 0:
        try:
            return 'ok', fn(*fargs)
        except Exception as exc:
            return 'error', f'{type(exc).__name__}: {exc}'[:200]
    import multiprocessing
    ctx = multiprocessing.get_context('fork')
    recv, send = ctx.Pipe(duplex=False)

    def _target(conn):
        try:
            conn.send(('ok', fn(*fargs)))
        except BaseException as exc:          # 자식에서는 무엇이든 메시지로 바꿔 보낸다
            try:
                conn.send(('error', f'{type(exc).__name__}: {exc}'[:200]))
            except Exception:
                pass
        finally:
            conn.close()

    proc = ctx.Process(target=_target, args=(send,), daemon=False)   # daemon 이면 자식의 자식을 금지해 도구가 풀을 만들 때 죽음
    proc.start()
    send.close()
    try:
        if recv.poll(limit_s):
            status, payload = recv.recv()
            proc.join(10)
            return status, payload
        proc.kill()
        proc.join(10)
        return 'timeout', None
    except EOFError:
        proc.join(10)
        return 'error', f'child_died exitcode={proc.exitcode}'
    finally:
        recv.close()


def prolif_stage(molh_ligand, protein_pdb, method):
    """ProLIF 단계 전체(단백질 수소 부가 + 상호작용 계산). 자식 프로세스에서 한 번에 돕니다."""
    return run_prolif(molh_ligand, protein_mol_with_h(protein_pdb, method))


# ── 도구 호출 ────────────────────────────────────────────────────────────────
def run_posebusters(mol_heavy, protein_pdb):
    from posebusters import PoseBusters
    buster = PoseBusters(config='dock')
    df = buster.bust(mol_pred=mol_heavy, mol_true=None, mol_cond=str(protein_pdb), full_report=True)
    row = df.iloc[0]
    return {str(k): (v.item() if hasattr(v, 'item') else v) for k, v in row.items()}


def run_prolif(molh_ligand, prot_mol_h):
    import prolif as plf
    lig = plf.Molecule.from_rdkit(molh_ligand)
    prot = plf.Molecule(prot_mol_h)
    fp = plf.Fingerprint(PROLIF_INTERACTIONS, count=True)
    # n_jobs=1 이 중요합니다. 기본값(None)은 노드의 CPU 수만큼 풀을 만들어 pose 마다 단백질을 모든
    # 워커에 복사합니다. Slurm 이 2코어만 주는데 수십 프로세스가 생기면 큰 단백질에서 메모리·시간이
    # 폭발합니다(294820 의 멈춤 후보 원인). 리간드 하나라 병렬이 득 될 것도 없습니다.
    try:
        fp.run_from_iterable([lig], prot, progress=False, n_jobs=1)
    except TypeError:   # n_jobs 가 없는 옛 ProLIF
        fp.run_from_iterable([lig], prot, progress=False)
    df = fp.to_dataframe()
    # 일어나지 않은 유형은 열 자체가 없습니다(탐침에서 HBDonor·HBAcceptor 만 나옴). 0 으로 채웁니다.
    counts = Counter({name: 0 for name in PROLIF_INTERACTIONS})
    for col in df.columns:
        # 열은 (ligand, protein_residue, interaction) 다층 인덱스
        inter = col[-1] if isinstance(col, tuple) else str(col)
        val = df[col].iloc[0]
        counts[str(inter)] += int(val) if val is not None else 0
    return dict(counts)


# ── 표본 처리 ────────────────────────────────────────────────────────────────
def process_system(system, poses, entities, ligand_entity, max_bytes, work, args, timing):
    import numpy as np
    poses = sorted(poses, key=lambda p: (p['model'], int(p['seed']), int(p['sample'])))
    if args.poses_per_system:
        step = max(1, len(poses) // args.poses_per_system)
        poses = poses[::step][:args.poses_per_system]
    rows = []
    smiles = ((ligand_entity or {}).get('canonical_smiles') or (ligand_entity or {}).get('smiles'))
    if not smiles or (isinstance(entities, tuple) and entities and entities[0] == 'error'):
        return rows
    template, _ = mp.template_from_smiles(smiles)
    n_t = template.GetNumAtoms()
    cache, system_skip = {}, None
    streak = 0   # 연속으로 시간 초과한 pose 수
    for p in poses:
        row = {k: p[k] for k in KEYS}
        row['pose_id'] = c41.pose_id_of(p)
        if system_skip:
            row['status'] = 'skipped'
            if system_skip == ['timeout_streak']:
                row['error_message'] = 'timeout_streak'
            rows.append(row); continue
        t0 = time.perf_counter()
        try:
            atoms = c41.read_atom_rows(p['input_path'], p.get('file_size_bytes'),
                                       p.get('file_mtime_ns'), max_bytes)
            gen = p['model']
            coords = None
            if gen in cache:
                chain, comp, name_to_t, rchains = cache[gen]
                coords = c41.ligand_coords_by_name(atoms, chain, comp, name_to_t, n_t)
            if coords is None:
                rec_rows, lig_rows, mapping_entry, reasons, _ = full.map_pose(
                    p['input_path'], p.get('file_size_bytes'), p.get('file_mtime_ns'),
                    entities, ligand_entity, max_bytes)
                if reasons:
                    row['status'] = 'skipped'
                    if set(reasons) & c41.SYSTEM_LEVEL_SKIP:
                        system_skip = list(reasons)
                    rows.append(row); continue
                if not mapping_entry.get('atom_mapping') or len(mapping_entry['atom_mapping']) != n_t:
                    row['status'] = 'skipped'; rows.append(row); continue
                chain, comp, name_to_t = c41.ligand_template_from_mapping(atoms, mapping_entry)
                rchains = c41.receptor_chains_from_rows(atoms, rec_rows)
                cache.setdefault(gen, (chain, comp, name_to_t, rchains))
                coords = c41.ligand_coords_from_mapping(atoms, mapping_entry, n_t)
            chain, comp, _, _ = cache[gen]
            pdb = work / f"{row['pose_id'].replace('|', '_')}.pdb"
            cropped, n_rec = write_receptor_pdb(p['input_path'], chain, comp, pdb,
                                                ligand_xyz=coords, crop_radius=args.crop_radius)
            row['receptor_cropped'] = cropped
            row['receptor_atoms'] = n_rec
            mol_heavy, molh = ligand_mol_with_h(template, coords)
            timed_out = False
            # PoseBusters — 자식 프로세스, 제한 시간 넘기면 죽이고 그 도구만 결측
            t1 = time.perf_counter()
            status, pb = call_with_limit(run_posebusters, args.pb_timeout, mol_heavy, pdb)
            if status == 'ok':
                row['pb_ok'] = True
                for k, v in pb.items():
                    row[f'pb::{k}'] = v
            elif status == 'timeout':
                row['pb_ok'] = False; row['pb_error'] = f'timeout>{args.pb_timeout:g}s'
                timing['pb_timeouts'] += 1; timed_out = True
            else:
                row['pb_ok'] = False; row['pb_error'] = pb
            pb_s = time.perf_counter() - t1
            timing['posebusters_s'] += pb_s
            # ProLIF — 단백질 수소 부가까지 자식에서
            t2 = time.perf_counter()
            status, pl = call_with_limit(prolif_stage, args.pl_timeout, molh, pdb, args.protonate)
            if status == 'ok':
                row['pl_ok'] = True
                for k, v in pl.items():
                    row[f'pl::{k}'] = v
            elif status == 'timeout':
                row['pl_ok'] = False; row['pl_error'] = f'timeout>{args.pl_timeout:g}s'
                timing['pl_timeouts'] += 1; timed_out = True
            else:
                row['pl_ok'] = False; row['pl_error'] = pl
            pl_s = time.perf_counter() - t2
            timing['prolif_s'] += pl_s
            row['status'] = 'computed'
            if timed_out or pb_s + pl_s > args.slow_pose_s:
                print(f"  느린 pose {row['pose_id']} PoseBusters {pb_s:.0f}s ProLIF {pl_s:.0f}s "
                      f"수용체 원자 {n_rec}{' (시간 초과)' if timed_out else ''}", flush=True)
            streak = streak + 1 if timed_out else 0
            if args.timeout_streak and streak >= args.timeout_streak:
                # 이 시스템은 pose 마다 멈춘다. 남은 pose 는 건너뛰어 샤드가 통째로 잡히지 않게 한다.
                system_skip = ['timeout_streak']
                timing['timeout_streak_systems'] += 1
                print(f"  {system}: 연속 {streak} pose 시간 초과 — 남은 pose 건너뜀", flush=True)
        except Exception as exc:
            row['status'] = 'error'; row['error_message'] = f'{type(exc).__name__}: {exc}'[:300]
        finally:
            timing['total_s'] += time.perf_counter() - t0
            if not args.keep_work:   # 실패한 pose 의 파일도 지운다(294820 작업 폴더에 남아 있던 것)
                for f in work.glob(f"{row['pose_id'].replace('|', '_')}*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
        rows.append(row)
    return rows


def run(args):
    import pandas as pd
    out = c41.ensure_dir(BASE / OUT_KIND / (OUT_BASE + (f'_{args.tag}' if args.tag else '')))
    work = c41.ensure_dir(out / 'work'); c41.ensure_dir(out / 'tmp'); c41.ensure_dir(out / 'cache')
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    print('OUTPUT_DIR:', out, flush=True)
    started = time.perf_counter()
    try:
        import posebusters; print('posebusters', getattr(posebusters, '__version__', '?'), flush=True)
        import prolif; print('prolif', getattr(prolif, '__version__', '?'), flush=True)
    except Exception as exc:
        raise SystemExit(f'도구 import 실패: {exc}')
    max_bytes = args.max_cif_mib * 1024 ** 2
    timing = Counter()
    if args.from_raw:
        # 도구 계산은 끝났고 대조 단계에서 죽은 실행(294436)을 되살리는 경로. 재계산 없음.
        frame = pd.read_parquet(args.from_raw)
        systems = sorted(frame['system_id'].astype(str).unique())
        print(f'저장본 재사용: {args.from_raw} | 시스템 {len(systems)}개 | pose {len(frame)}', flush=True)
    else:
        by_system = c41.load_index_systems(args.index_run)
        # 표본 대조 모드는 기본 20개. (샤드 모드의 기본은 전체 — 294816 이 20개로만 돈 원인이 이 기본값이었음)
        systems = c41.select_systems(sorted(by_system), args.max_systems or 20)
        ligand_entity = {}
        with (args.roles_run / 'input_entities.csv').open(newline='', encoding='utf-8') as handle:
            for r in csv.DictReader(handle):
                if r.get('input_kind') == 'ligand':
                    ligand_entity.setdefault(r['system_id'], r)
        print(f'표본 시스템 {len(systems)}개 | 시스템당 pose {args.poses_per_system or 100} '
              f'| 수소 부가 {args.protonate}', flush=True)
        rows = []
        for i, system in enumerate(systems, start=1):
            try:
                meta_src = by_system[system][0]
                meta = {'manifest_path': meta_src['manifest_path'], 'manifest_sha256': meta_src['manifest_sha256']}
                _r, ents, _d = roles.inspect_input(system, meta, max_bytes, 30)
            except Exception as exc:
                ents = ('error', f'{type(exc).__name__}: {exc}')
            rows += process_system(system, by_system[system], ents, ligand_entity.get(system),
                                   max_bytes, work, args, timing)
            print(f'  {i}/{len(systems)} {system}  누적 pose {len(rows)}  '
                  f'(PoseBusters {timing["posebusters_s"]:.0f}s, ProLIF {timing["prolif_s"]:.0f}s)', flush=True)
        frame = pd.DataFrame(rows)
        c41.write_parquet(out / 'tool_raw.parquet', frame)
    computed = frame[frame['status'] == 'computed'] if 'status' in frame else frame
    pb_cols = sorted(c for c in frame.columns if c.startswith('pb::'))
    pl_cols = sorted(c for c in frame.columns if c.startswith('pl::'))
    print('', flush=True)
    print(f'computed {len(computed)} / {len(frame)} | PoseBusters 성공 '
          f'{int(computed["pb_ok"].eq(True).sum()) if "pb_ok" in computed else 0} | ProLIF 성공 '
          f'{int(computed["pl_ok"].eq(True).sum()) if "pl_ok" in computed else 0}', flush=True)
    if 'pb_error' in frame:
        print('PoseBusters 오류:', Counter(frame['pb_error'].dropna()).most_common(3), flush=True)
    if 'pl_error' in frame:
        print('ProLIF 오류:', Counter(frame['pl_error'].dropna()).most_common(3), flush=True)
    print('', flush=True)
    print(f'*** PoseBusters 열 {len(pb_cols)}개 ***', flush=True)
    for c in pb_cols:
        v = computed[c].dropna()
        print(f'  {c[4:]:50s} dtype={str(v.dtype):8s} 예={list(v.head(3))}', flush=True)
    print(f'*** ProLIF 열 {len(pl_cols)}개 ***', flush=True)
    for c in pl_cols:
        v = computed[c].dropna()
        print(f'  {c[4:]:50s} 평균={v.mean():.3f} 예={list(v.head(3))}', flush=True)

    # ── 대조 (대응표에 있는 열이 있을 때만) ────────────────────────────────────
    corr_rows = []
    if not args.probe:
        mine = {}
        for path, cols in ((args.validity, list(POSEBUSTERS_MAP)), (args.interaction, list(PROLIF_MAP))):
            if path and Path(path).exists():
                import pyarrow.parquet as pq
                have = set(pq.ParquetFile(path).schema.names)
                want = [c for c in cols if c != 'val_strain_energy_log1p']
                if 'val_strain_energy_log1p' in cols:
                    want.append('val_strain_energy')          # log1p 는 여기서 만든다
                missing = [c for c in want if c not in have]
                if missing:
                    print(f'  주의: {Path(path).name} 에 없는 열 {missing} — 그 행은 비교에서 빠진다', flush=True)
                src = pd.read_parquet(path, columns=['pose_id'] + [c for c in want if c in have])
                if 'val_strain_energy' in src.columns and 'val_strain_energy_log1p' in cols:
                    import numpy as np
                    src['val_strain_energy_log1p'] = np.log1p(src['val_strain_energy'].clip(lower=0))
                mine.update({c: dict(zip(src['pose_id'], src[c])) for c in src.columns if c != 'pose_id'})
        merged = computed.copy()
        for c, d in mine.items():
            merged[c] = merged['pose_id'].map(d)
        for ours, cands in list(POSEBUSTERS_MAP.items()) + list(PROLIF_MAP.items()):
            if ours not in merged:
                continue
            prefix = 'pb::' if ours in POSEBUSTERS_MAP else 'pl::'
            tool_cols = [f'{prefix}{c}' for c in cands if f'{prefix}{c}' in merged]
            if not tool_cols:
                corr_rows.append({'ours': ours, 'tool_column': None, 'spearman': None, 'n': 0,
                                  'note': '대응 열 없음 — --probe 출력으로 대응표 수정 필요'}); continue
            # ProLIF 는 후보를 합산(HBDonor+HBAcceptor 등), PoseBusters 는 후보 각각과 비교
            pairs = ([('+'.join(c[4:] for c in tool_cols), merged[tool_cols].fillna(0).sum(axis=1))]
                     if prefix == 'pl::' else
                     [(c[4:], pd.to_numeric(merged[c], errors='coerce')) for c in tool_cols])
            for name, tool_vals in pairs:
                ours_vals = pd.to_numeric(merged[ours], errors='coerce')
                rho, n = spearman(ours_vals, tool_vals)
                within = within_system_spearman(merged['system_id'], ours_vals, tool_vals)
                corr_rows.append({'ours': ours, 'tool_column': name,
                                  'spearman': (round(rho, 3) if rho is not None else None), 'n': n,
                                  'within_mean': within['mean'], 'within_median': within['median'],
                                  'within_min': within['min'], 'within_systems': within['systems'],
                                  'within_constant': within['constant'],
                                  'ours_mean': round(float(ours_vals.mean()), 3),
                                  'tool_mean': (round(float(tool_vals.mean()), 3) if tool_vals.notna().any() else None),
                                  'ours_zero_share': round(float((ours_vals == 0).mean()), 3),
                                  'tool_zero_share': round(float((tool_vals == 0).mean()), 3),
                                  'note': ''})
        audit.save_csv(out / 'correlation.csv', corr_rows,
                       ('ours', 'tool_column', 'spearman', 'n', 'within_mean', 'within_median',
                        'within_min', 'within_systems', 'within_constant', 'ours_mean', 'tool_mean',
                        'ours_zero_share', 'tool_zero_share', 'note'))
        print('', flush=True)
        print('*** 대조 — pooled rho | 시스템 내 rho 평균/중앙/최소 (시스템 수, 한쪽이 상수인 시스템 수) '
              '| 평균값 우리/도구 | 0 비율 우리/도구 ***', flush=True)
        for r in corr_rows:
            print(f"  {r['ours']:28s} vs {str(r['tool_column']):40s} pooled={r['spearman']}  "
                  f"within={r.get('within_mean')}/{r.get('within_median')}/{r.get('within_min')} "
                  f"({r.get('within_systems')}, const {r.get('within_constant')})  "
                  f"mean={r.get('ours_mean')}/{r.get('tool_mean')}  zero={r.get('ours_zero_share')}/{r.get('tool_zero_share')}  "
                  f"{r['note']}", flush=True)
    helper.write_json(out / 'toolcheck_report.json', {
        'version': VERSION, 'probe': bool(args.probe), 'systems': len(systems), 'poses': int(len(frame)),
        'computed': int(len(computed)), 'posebusters_columns': [c[4:] for c in pb_cols],
        'prolif_columns': [c[4:] for c in pl_cols], 'correlations': corr_rows,
        'protonate': args.protonate, 'timing': dict(timing),
        'elapsed_seconds': time.perf_counter() - started})
    print('', flush=True)
    print(f'RUN_COMPLETE — {time.perf_counter() - started:.0f}s', flush=True)


def run_shard(args):
    """시스템을 num_shards 등분해 shard_index 번째를 계산합니다. 41번과 같은 체크포인트 규약."""
    import pandas as pd
    out = c41.ensure_dir(BASE / OUT_KIND / (OUT_BASE + (f'_{args.tag}' if args.tag else '')))
    shards = c41.ensure_dir(out / 'shards')
    work = c41.ensure_dir(out / 'work' / f'shard_{args.shard_index:04d}')
    c41.ensure_dir(out / 'tmp'); c41.ensure_dir(out / 'cache')
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    shard_path = shards / f'shard_{args.shard_index:04d}.parquet'
    done_marker = shards / f'shard_{args.shard_index:04d}.done'
    if done_marker.exists() and shard_path.exists():
        print(f'SHARD {args.shard_index}: 이미 완료되어 건너뜁니다(resume).', flush=True)
        return 0
    if shard_path.exists() and not done_marker.exists():
        helper.checked_path(shard_path).unlink()
        print(f'SHARD {args.shard_index}: 불완전 파일 제거 후 재생성합니다.', flush=True)
    started = time.perf_counter()
    try:
        import posebusters; import prolif
    except Exception as exc:
        raise SystemExit(f'도구 import 실패: {exc}')
    max_bytes = args.max_cif_mib * 1024 ** 2
    by_system = c41.load_index_systems(args.index_run)
    all_systems = c41.select_systems(sorted(by_system), args.max_systems)
    my_systems = [s for i, s in enumerate(all_systems) if i % args.num_shards == args.shard_index]
    print(f'전체 시스템 {len(by_system)}개 중 대상 {len(all_systems)}개'
          + (f' (--max-systems {args.max_systems} 표본)' if args.max_systems else ' (전체)'), flush=True)
    ligand_entity = {}
    with (args.roles_run / 'input_entities.csv').open(newline='', encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            if r.get('input_kind') == 'ligand':
                ligand_entity.setdefault(r['system_id'], r)
    print(f'SHARD {args.shard_index}/{args.num_shards}: 시스템 {len(my_systems)}개 '
          f'| 시스템당 pose {args.poses_per_system or "전부"} | 수소 부가 {args.protonate}', flush=True)
    # 시스템 단위 체크포인트 — 시간 제한에 걸려도 끝낸 시스템은 다시 계산하지 않습니다(294820 교훈).
    partial = c41.ensure_dir(shards / f'partial_{args.shard_index:04d}')
    rows, status_counter, timing = [], Counter(), Counter()
    resumed = 0
    for n_done, system in enumerate(my_systems, start=1):
        part_path = partial / f'{system}.parquet'
        sys_rows = None
        if part_path.exists():
            try:
                sys_rows = pd.read_parquet(part_path).to_dict('records')
                resumed += 1
            except Exception:
                # 쓰는 도중 죽어 잘린 파일. 지우고 다시 계산합니다.
                helper.checked_path(part_path).unlink()
                print(f'SHARD {args.shard_index}: {system} 체크포인트가 깨져 다시 계산', flush=True)
        if sys_rows is None:
            t_sys = time.perf_counter()
            try:
                meta_src = by_system[system][0]
                meta = {'manifest_path': meta_src['manifest_path'], 'manifest_sha256': meta_src['manifest_sha256']}
                _r, ents, _d = roles.inspect_input(system, meta, max_bytes, 30)
            except Exception as exc:
                ents = ('error', f'{type(exc).__name__}: {exc}')
            raw = process_system(system, by_system[system], ents, ligand_entity.get(system),
                                 max_bytes, work, args, timing)
            sys_rows = []
            if not raw:
                # 리간드 SMILES 가 없거나 역할 판정 오류면 process_system 이 빈 목록을 냅니다. 상태를 남깁니다.
                for p_ in by_system[system]:
                    sys_rows.append({**{k: p_[k] for k in KEYS}, 'pose_id': c41.pose_id_of(p_),
                                     'status': 'skipped', 'error_message': 'no_smiles_or_role_error'})
            for r in raw:
                sys_rows.append(feature_row(r))
            sys_frame = pd.DataFrame(sys_rows)
            for c in TOOL_FEATURES:
                if c not in sys_frame.columns:
                    sys_frame[c] = None
            c41.write_parquet(part_path, sys_frame)
            n_rec = next((r.get('receptor_atoms') for r in sys_rows if r.get('receptor_atoms')), None)
            n_to = sum(1 for r in sys_rows
                       if str(r.get('pb_error', '')).startswith('timeout') or str(r.get('pl_error', '')).startswith('timeout'))
            print(f'SHARD {args.shard_index}: {system} pose {len(sys_rows)} '
                  f'{time.perf_counter() - t_sys:.0f}s (수용체 원자 {n_rec}'
                  f'{f", 시간 초과 pose {n_to}" if n_to else ""})', flush=True)
        rows.extend(sys_rows)
        for r in sys_rows:
            status_counter[r.get('status') or 'unknown'] += 1
        if n_done % 2 == 0 or n_done == len(my_systems):
            el = time.perf_counter() - started
            print(f'SHARD {args.shard_index}: 시스템 {n_done}/{len(my_systems)} pose {len(rows)} '
                  f'({el:.0f}s, PoseBusters {timing["posebusters_s"]:.0f}s, ProLIF {timing["prolif_s"]:.0f}s'
                  f'{f", 재개 {resumed}" if resumed else ""})', flush=True)
    frame = pd.DataFrame(rows)
    for c in TOOL_FEATURES:
        if c not in frame.columns:
            frame[c] = None
    c41.write_parquet(shard_path, frame)
    helper.write_json(done_marker, {
        'shard_index': args.shard_index, 'num_shards': args.num_shards, 'systems': len(my_systems),
        'poses': len(rows), 'status_counts': dict(status_counter), 'timing': dict(timing),
        'resumed_systems': resumed, 'crop_radius': args.crop_radius,
        'pb_timeout_s': args.pb_timeout, 'pl_timeout_s': args.pl_timeout, 'timeout_streak': args.timeout_streak,
        'elapsed_seconds': time.perf_counter() - started})
    print('SHARD STATUS:', 'OK' if status_counter.get('error', 0) == 0 else 'HAS_ERRORS', flush=True)
    print('SHARD POSES:', len(rows), '| COMPUTED:', status_counter.get('computed', 0),
          '| SKIPPED:', status_counter.get('skipped', 0), '| ERRORS:', status_counter.get('error', 0),
          flush=True)
    return 0


def run_merge(args):
    """샤드를 합쳐 tool_features.parquet 와 보고서를 씁니다. 44번이 이 parquet 를 읽습니다."""
    import pandas as pd
    import pyarrow.parquet as pq
    out = c41.ensure_dir(BASE / OUT_KIND / (OUT_BASE + (f'_{args.tag}' if args.tag else '')))
    files = sorted((out / 'shards').glob('shard_*.parquet'))
    if not files:
        raise FileNotFoundError('병합할 샤드 parquet 이 없습니다.')
    started = time.perf_counter()
    merged = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if merged.duplicated(list(KEYS)).any():
        raise RuntimeError('샤드 병합에 pose 식별자 중복이 있습니다.')
    merged = merged.sort_values(list(KEYS), kind='mergesort').reset_index(drop=True)
    for c in TOOL_FEATURES:
        merged[c] = pd.to_numeric(merged[c], errors='coerce') if c in merged else float('nan')
    c41.write_parquet(out / 'tool_features.parquet', merged)
    idx_total = 0
    for batch in pq.ParquetFile(args.index_run / 'pose_index.parquet').iter_batches(
            batch_size=50000, columns=['status'], use_threads=False):
        idx_total += sum(1 for s_ in batch.column('status').to_pylist() if s_ == 'ok')
    status_counter = Counter(merged['status'].fillna('unknown'))
    computed = merged[merged['status'] == 'computed']
    pb_ok = int(computed['pb_ok'].eq(True).sum()) if 'pb_ok' in computed else 0
    pl_ok = int(computed['pl_ok'].eq(True).sum()) if 'pl_ok' in computed else 0
    variance, summary = {}, {}
    if len(computed):
        g = computed.groupby('system_id')
        for f in TOOL_FEATURES:
            nun = g[f].nunique(dropna=True)
            variance[f] = {'constant_share': round(float((nun <= 1).mean()), 4), 'systems': int(nun.size)}
            summary[f] = {'mean': (round(float(computed[f].mean()), 4) if computed[f].notna().any() else None),
                          'missing_share': round(float(computed[f].isna().mean()), 4)}
    errors = Counter()
    for col in ('pb_error', 'pl_error', 'error_message'):
        if col in merged:
            for v in merged[col].dropna():
                errors[f'{col}: {str(v)[:80]}'] += 1
    audit.save_csv(out / 'pose_status.csv',
                   merged[[*KEYS, 'pose_id', 'status', 'pb_ok', 'pl_ok', 'error_message']].to_dict('records'),
                   (*KEYS, 'pose_id', 'status', 'pb_ok', 'pl_ok', 'error_message'))
    helper.write_json(out / 'feature_spec.json', specification())
    report = {
        'version': VERSION, 'mode': 'merge', 'output_dir': str(out), 'shards_merged': len(files),
        'poses_merged': int(len(merged)), 'index_ok_poses': idx_total,
        'completeness_ok': bool(len(merged) == idx_total), 'status_counts': dict(status_counter),
        'posebusters_ok': pb_ok, 'prolif_ok': pl_ok,
        'posebusters_timeouts': (int(merged['pb_error'].astype(str).str.startswith('timeout').sum())
                                 if 'pb_error' in merged else 0),
        'prolif_timeouts': (int(merged['pl_error'].astype(str).str.startswith('timeout').sum())
                            if 'pl_error' in merged else 0),
        'timeout_streak_skipped': (int(merged['error_message'].astype(str).eq('timeout_streak').sum())
                                   if 'error_message' in merged else 0),
        'receptor_cropped_share': (round(float(computed['receptor_cropped'].eq(True).mean()), 4)
                                   if 'receptor_cropped' in computed and len(computed) else None),
        'systems_computed': int(computed['system_id'].nunique()) if len(computed) else 0,
        'features': list(TOOL_FEATURES), 'within_system_variance': variance, 'summary': summary,
        'top_errors': dict(errors.most_common(10)), 'elapsed_seconds': time.perf_counter() - started}
    helper.write_json(out / 'merge_report.json', report)
    ok = report['completeness_ok'] or args.allow_partial
    helper.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': 'TOOL_FEATURES_COMPLETE' if ok else 'INCOMPLETE',
        'output_dir': str(out), 'poses': int(len(merged)), 'index_ok_poses': idx_total,
        'computed': status_counter.get('computed', 0), 'posebusters_ok': pb_ok, 'prolif_ok': pl_ok})
    print('MERGE:', 'OK' if ok else 'INCOMPLETE', '| poses', len(merged), '/', idx_total,
          '| computed', status_counter.get('computed', 0), '| skipped', status_counter.get('skipped', 0),
          '| errors', status_counter.get('error', 0), '| PoseBusters ok', pb_ok, '| ProLIF ok', pl_ok,
          '| timeouts PB', report['posebusters_timeouts'], 'PL', report['prolif_timeouts'],
          '| streak-skipped', report['timeout_streak_skipped'], flush=True)
    print('시스템 내 상수 비율 / 결측 비율 (feature 별):', flush=True)
    for f in TOOL_FEATURES:
        v, sm = variance.get(f), summary.get(f)
        if v:
            print(f"  {f:48s} const {v['constant_share']:.3f}  missing {sm['missing_share']:.3f}  "
                  f"mean {sm['mean']}", flush=True)
    if errors:
        print('오류 상위:', dict(errors.most_common(5)), flush=True)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description='42·43번 직접 구현을 PoseBusters·ProLIF 와 표본 대조 / 전체 생산(샤드)')
    parser.add_argument('--shard-index', type=int, default=None,
                        help='샤드 모드. 생략하고 SLURM_ARRAY_TASK_ID 가 있으면 그 값을 씁니다.')
    parser.add_argument('--num-shards', type=int, default=200)
    parser.add_argument('--merge', action='store_true', help='샤드 병합 모드')
    parser.add_argument('--allow-partial', action='store_true', help='병합: 샤드가 일부만 있어도 완료로 침(표본용)')
    parser.add_argument('--index-run', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--roles-run', type=Path, default=DEFAULT_ROLES)
    parser.add_argument('--validity', type=Path, default=DEFAULT_VALIDITY)
    parser.add_argument('--interaction', type=Path, default=DEFAULT_INTERACTION)
    parser.add_argument('--max-systems', type=int, default=None,
                        help='표본 대조 모드 기본 20. 샤드(전체 생산) 모드는 생략하면 전체 시스템.')
    parser.add_argument('--poses-per-system', type=int, default=None, help='생략하면 100개 전부')
    parser.add_argument('--probe', action='store_true', help='열 이름·예시값만 찍는다(시스템 2개 권장)')
    parser.add_argument('--protonate', choices=('openbabel', 'rdkit', 'pdbfixer'), default='openbabel',
                        help='단백질 수소 부가. 서버엔 openbabel 이 있음(기본). pdbfixer 는 없음')
    parser.add_argument('--keep-work', action='store_true')
    parser.add_argument('--pb-timeout', type=float, default=120.0,
                        help='PoseBusters pose 당 제한(초). 넘기면 그 pose 의 pb_* 만 결측. 0 이면 제한 없음. 정상 ≈0.6s')
    parser.add_argument('--pl-timeout', type=float, default=300.0,
                        help='ProLIF(수소 부가 포함) pose 당 제한(초). 0 이면 제한 없음. 정상 ≈3s')
    parser.add_argument('--timeout-streak', type=int, default=3,
                        help='한 시스템에서 이 수만큼 연속 시간 초과면 남은 pose 를 건너뜀. 0 이면 끄기')
    parser.add_argument('--slow-pose-s', type=float, default=60.0,
                        help='두 도구 합계가 이 초를 넘는 pose 를 로그에 찍음')
    parser.add_argument('--crop-radius', type=float, default=12.0,
                        help='수용체를 리간드 중원자에서 이 거리(Å) 안의 잔기만 남김. 0 이면 전체. 기본 12.')
    parser.add_argument('--from-raw', type=Path, default=None,
                        help='이미 저장된 tool_raw.parquet 로 대조만 다시 한다(도구 재계산 없음).')
    parser.add_argument('--max-cif-mib', type=int, default=128)
    parser.add_argument('--tag', type=str, default=None)
    args = parser.parse_args()
    args.index_run = args.index_run.absolute(); args.roles_run = args.roles_run.absolute()
    if args.shard_index is None and os.environ.get('SLURM_ARRAY_TASK_ID') and not args.merge:
        args.shard_index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    if args.merge:
        raise SystemExit(run_merge(args))
    if args.shard_index is not None:
        if not 0 <= args.shard_index < args.num_shards:
            raise SystemExit(f'shard-index {args.shard_index} 는 0..{args.num_shards - 1} 이어야 합니다.')
        raise SystemExit(run_shard(args))
    run(args)


if __name__ == '__main__':
    main()
