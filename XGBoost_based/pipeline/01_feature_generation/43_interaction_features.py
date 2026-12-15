#!/usr/bin/env python3
"""feature 추가 (c) — 상호작용의 종류와 기하. "무엇이 어떤 각도로 닿나".

**왜** (개발일지 §9.3, ECIF 2021, 38번 점수 쪽 실패 27개)

    기존 접촉 feature 13개는 "몇 개가 닿나"만 셉니다. 16번이 유형(수소결합·소수성·
    염다리·방향족)을 세긴 했지만 **거리만** 보고 각도·평면을 안 봅니다. 수소결합은
    각도가 틀리면 수소결합이 아니고, 방향족 접촉은 평면이 안 맞으면 쌓임이 아닙니다.
    π-쌓임·양이온-π·할로겐 결합·금속 배위는 유형 자체가 없습니다.

**ProLIF 를 안 쓰고 직접 쓴 이유** (42번과 같음)

    경계값을 파일 안에 못 박아야 재현이 됩니다. 그리고 ProLIF 는 단백질에 명시적
    수소를 요구하는데(수용체 46만 개 수소 부가 = 300~1,400 CPU-시간), 여기서는
    **리간드만 RDKit 으로 수소를 붙이고 단백질은 잔기 템플릿으로 공여체·받개를 정하는
    중간 경로**를 씁니다. 단백질 쪽 각도는 수소 대신 **앞 원자(antecedent)** 로 근사합니다.
    정확도가 낮은 대신 비용이 1/50 입니다. 효과가 보이면 정식 경로로 올립니다.

**입력은 41·42번과 같습니다** — 06 원자 대응으로 템플릿 순서로 맞춘 리간드 좌표 +
    같은 파일의 수용체 중원자(잔기명·원자명 포함) + 물·금속.

**feature 8개** (pose 마다 다릅니다)

    int_hbond_count         거리 와 각도 기준을 모두 만족하는 수소결합 수
    int_hbond_best_angle    그중 가장 좋은(큰) 각도 (도). 없으면 null
    int_pi_stack_count      π-π 쌓임 수 (face-to-face + edge-to-face)
    int_pi_stack_min_dist   가장 가까운 쌓임의 고리 중심 거리 (Å). 없으면 null
    int_cation_pi_count     양이온-π 수 (리간드 양이온↔단백질 고리, 단백질 양이온↔리간드 고리)
    int_halogen_bond_count  할로겐 결합 수 (리간드 C–X ··· 단백질 O/N/S)
    int_metal_coord_count   금속 2.8Å 이내 리간드 N/O/S 수
    int_buried_polar_unsat  매몰됐는데(주변 단백질 중원자 >= 6) 3.5Å 안에 짝 극성 원자가 없는
                            리간드 N/O 수. 알려진 강한 벌점 항

**진단 열**: int_lig_donors, int_lig_acceptors, int_lig_arom_rings, int_lig_cations,
    int_lig_halogens, int_lig_polar, int_prot_arom_rings_8A, int_metals_6A, int_mapping_reused

**GT 를 쓰지 않습니다.** 라벨을 읽지 않으며 4,603 시스템 전부 처리합니다.

출력: out/interaction_geom/43_run_interaction[_TAG]/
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

# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('common/paths.py 를 찾지 못했습니다. pipeline/ 안에서 실행해야 합니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)

_c41_path = _paths.locate('41_consensus_features.py')
_spec = importlib.util.spec_from_file_location('consensus_support', _c41_path)
c41 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c41)
full = c41.full
mp = c41.mp
roles = c41.roles
audit = c41.audit
helper = c41.helper

VERSION = 'interaction_geom_0.1.0'
OUT_KIND = 'interaction_geom'
OUT_BASE = '43_run_interaction'
BASE = c41.BASE
DEFAULT_INDEX = c41.DEFAULT_INDEX
DEFAULT_ROLES = c41.DEFAULT_ROLES
KEYS = c41.KEYS

# ── 사전 등록 경계값 (PLIP·ProLIF 기본값 계열) ──────────────────────────────
HBOND_DIST = 3.5          # 공여체–받개 중원자 거리 (Å)
HBOND_ANGLE_H = 130.0     # 리간드 공여체: D–H···A 각도 >= (명시적 수소)
HBOND_ANGLE_X = 100.0     # 단백질 공여체: X–D···A 각도 >= (수소 대신 앞 원자, 근사)
PISTACK_DIST = 5.5        # 고리 중심 거리 <=
PISTACK_F2F_ANGLE = 30.0  # face-to-face: 평면 각도 <=
PISTACK_F2F_OFFSET = 2.0  # face-to-face: 중심 오프셋 <=
PISTACK_E2F_LO, PISTACK_E2F_HI = 60.0, 90.0   # edge-to-face: 평면 각도 범위
CATIONPI_DIST = 6.0       # 양이온–고리 중심 거리 <=
CATIONPI_ANGLE = 30.0     # 고리 법선과 (중심→양이온) 각도 <=
HALOGEN_DIST = 4.0        # X···A 거리 <=
HALOGEN_ANGLE = 140.0     # C–X···A 각도 >=
METAL_DIST = 2.8          # 금속–리간드 N/O/S 거리 <=
BURIED_NEIGHBORS = 6      # 4.5Å 안 단백질 중원자 수 >= 이면 매몰
BURIED_RADIUS = 4.5
UNSAT_DIST = 3.5          # 이 거리 안에 단백질 N/O 가 없으면 짝 없음
PROT_RING_SEARCH = 8.0    # 리간드 근처 단백질 고리만 (중심 거리)

FEATURES = ('int_hbond_count', 'int_hbond_best_angle', 'int_pi_stack_count',
            'int_pi_stack_min_dist', 'int_cation_pi_count', 'int_halogen_bond_count',
            'int_metal_coord_count', 'int_buried_polar_unsat')
DIAGNOSTICS = ('int_lig_donors', 'int_lig_acceptors', 'int_lig_arom_rings', 'int_lig_cations',
               'int_lig_halogens', 'int_lig_polar', 'int_prot_arom_rings_8A', 'int_metals_6A',
               'int_hbond_lig_donor_count', 'int_hbond_lig_acceptor_count', 'int_mapping_reused')

# ── 단백질 잔기 템플릿 ────────────────────────────────────────────────────────
# 공여체: 원자명 -> 앞 원자(각도 근사용). 받개: 원자명 집합.
BACKBONE_DONOR = {'N': 'CA'}
BACKBONE_ACCEPTOR = {'O', 'OXT'}
SIDE_DONOR = {
    'ARG': {'NE': 'CD', 'NH1': 'CZ', 'NH2': 'CZ'}, 'ASN': {'ND2': 'CG'}, 'GLN': {'NE2': 'CD'},
    'HIS': {'ND1': 'CG', 'NE2': 'CD2'}, 'LYS': {'NZ': 'CE'}, 'SER': {'OG': 'CB'},
    'THR': {'OG1': 'CB'}, 'TYR': {'OH': 'CZ'}, 'TRP': {'NE1': 'CD1'}, 'CYS': {'SG': 'CB'},
}
SIDE_ACCEPTOR = {
    'ASP': {'OD1', 'OD2'}, 'GLU': {'OE1', 'OE2'}, 'ASN': {'OD1'}, 'GLN': {'OE1'},
    'HIS': {'ND1', 'NE2'}, 'SER': {'OG'}, 'THR': {'OG1'}, 'TYR': {'OH'}, 'MET': {'SD'},
    'CYS': {'SG'},
}
AROMATIC_RINGS = {
    'PHE': [('CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ')],
    'TYR': [('CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ')],
    'TRP': [('CD2', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'), ('CG', 'CD1', 'NE1', 'CE2', 'CD2')],
    'HIS': [('CG', 'ND1', 'CD2', 'CE1', 'NE2')],
}
CATION_CENTERS = {'LYS': 'NZ', 'ARG': 'CZ'}
AMINO = set(SIDE_DONOR) | set(SIDE_ACCEPTOR) | set(AROMATIC_RINGS) | {
    'ALA', 'GLY', 'ILE', 'LEU', 'PRO', 'VAL', 'MET', 'PHE', 'TRP', 'MSE', 'SEC', 'PYL'}
WATER = {'HOH', 'WAT', 'DOD', 'H2O'}
HALOGENS = {'Cl', 'Br', 'I'}
POLAR = {'N', 'O'}


def feature_definitions():
    return {
        'int_hbond_count': {'unit': 'count', 'definition': f'공여체–받개 중원자 거리 <= {HBOND_DIST}Å 이고 각도(리간드 공여체 D–H···A >= {HBOND_ANGLE_H}°, 단백질 공여체 X–D···A >= {HBOND_ANGLE_X}°)를 만족하는 쌍 수.'},
        'int_hbond_best_angle': {'unit': 'degree', 'definition': '만족한 수소결합 중 최대 각도. 없으면 null.'},
        'int_pi_stack_count': {'unit': 'count', 'definition': f'리간드–단백질 방향족 고리 쌍 중 중심 거리 <= {PISTACK_DIST}Å 이고 (평면 각도 <= {PISTACK_F2F_ANGLE}° 이며 오프셋 <= {PISTACK_F2F_OFFSET}Å) 또는 (평면 각도 {PISTACK_E2F_LO}~{PISTACK_E2F_HI}°)인 수.'},
        'int_pi_stack_min_dist': {'unit': 'angstrom', 'definition': '만족한 쌓임 중 최소 중심 거리. 없으면 null.'},
        'int_cation_pi_count': {'unit': 'count', 'definition': f'양이온–방향족 고리 중심 거리 <= {CATIONPI_DIST}Å 이고 고리 법선과의 각도 <= {CATIONPI_ANGLE}° 인 쌍 수. 양방향.'},
        'int_halogen_bond_count': {'unit': 'count', 'definition': f'리간드 C–X(Cl·Br·I)···단백질 O/N/S 거리 <= {HALOGEN_DIST}Å 이고 C–X···A >= {HALOGEN_ANGLE}° 인 수.'},
        'int_metal_coord_count': {'unit': 'count', 'definition': f'구조 내 금속과 거리 <= {METAL_DIST}Å 인 리간드 N/O/S 수.'},
        'int_buried_polar_unsat': {'unit': 'count', 'definition': f'{BURIED_RADIUS}Å 안 단백질 중원자가 {BURIED_NEIGHBORS}개 이상(매몰)인데 {UNSAT_DIST}Å 안에 단백질 N/O 가 없는 리간드 N/O 수.'},
    }


def specification():
    return {
        'schema_version': VERSION,
        'scope': '단백질–리간드 상호작용의 유형과 기하(category 10). 중원자 + 리간드 수소.',
        'features': feature_definitions(),
        'method': {
            'ligand_typing': 'RDKit 템플릿 분자(42번과 같은 경로). 공여체 = N/O 에 수소 >= 1, 받개 = O 전부 + 수소 없고 양전하 아닌 N(방향족 포함), 양이온 = 형식 양전하 원자, 방향족 고리 = RDKit 고리 정보.',
            'ligand_hydrogens': 'AddHs(addCoords) 후 중원자 고정 MMFF 수소 최적화(42번과 동일). D–H···A 각도에만 씀.',
            'protein_typing': '20개 아미노산 잔기 템플릿(코드 고정). 공여체 앞 원자로 각도 근사. 물은 거리만으로 공여체·받개.',
            'protein_rings': 'PHE·TYR·TRP(6·5)·HIS 고리 원자명 템플릿. 최소제곱 평면·법선.',
            'burial': f'리간드 원자 {BURIED_RADIUS}Å 안 단백질 중원자 수.'},
        'approximations': [
            '단백질 수소가 없어 공여체 각도를 X–D···A 로 근사한다. 명시적 수소 기준(DHA >= 130°)보다 느슨하다.',
            'HIS 양성자화 상태를 모르므로 ND1·NE2 를 공여체와 받개 양쪽으로 본다.',
            '물은 각도 없이 거리만으로 센다.',
            '금속 배위는 거리만 보며 배위 기하(사면체·팔면체)는 검사하지 않는다.'],
        'gt': 'GT·라벨 미사용.',
    }


# ── 기하 ────────────────────────────────────────────────────────────────────
def angle_deg(a, b, c):
    """각 ABC (도)."""
    import numpy as np
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cosv = float(np.clip(v1 @ v2 / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def ring_geom(xyz):
    import numpy as np
    c = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz - c, full_matrices=False)
    return c, vt[-1]


def plane_angle(n1, n2):
    import numpy as np
    cosv = float(np.clip(abs(n1 @ n2), 0.0, 1.0))
    return math.degrees(math.acos(cosv))


# ── 리간드 유형 ──────────────────────────────────────────────────────────────
def ligand_template(smiles):
    """템플릿 분자와 pose 마다 불변인 유형 정보."""
    from rdkit import Chem
    mol, _ = mp.template_from_smiles(smiles)
    donors, acceptors, cations, halogens, polar = [], [], [], [], []
    for a in mol.GetAtoms():
        s, i = a.GetSymbol(), a.GetIdx()
        if s in POLAR:
            polar.append(i)
            if a.GetTotalNumHs() >= 1:
                donors.append(i)
            if s == 'O' or (a.GetTotalNumHs() == 0 and a.GetFormalCharge() <= 0
                            and not (s == 'N' and a.GetDegree() == 3 and not a.GetIsAromatic())):
                acceptors.append(i)
        if a.GetFormalCharge() > 0:
            cations.append(i)
        if s in HALOGENS:
            nb = [n.GetIdx() for n in a.GetNeighbors()]
            if len(nb) == 1 and mol.GetAtomWithIdx(nb[0]).GetSymbol() == 'C':
                halogens.append((nb[0], i))
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()
             if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    metal_ligands = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in ('N', 'O', 'S')]
    return {'mol': mol, 'n': mol.GetNumAtoms(), 'donors': donors, 'acceptors': acceptors,
            'cations': cations, 'halogens': halogens, 'polar': polar, 'rings': rings,
            'metal_ligands': metal_ligands}


def ligand_hydrogens(mol, xyz, donors):
    """리간드 공여체마다 붙은 수소 좌표(42번과 같은 수소 부가·최적화)."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D
    mm = Chem.Mol(mol)
    mm.RemoveAllConformers()
    conf = Chem.Conformer(mm.GetNumAtoms())
    for i, (x, y, z) in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mm.AddConformer(conf, assignId=True)
    molh = Chem.AddHs(mm, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(molh)
    if props is not None:
        ff = AllChem.MMFFGetMoleculeForceField(molh, props)
        for a in molh.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.AddFixedPoint(a.GetIdx())
        ff.Minimize(maxIts=100)
    pos = np.asarray(molh.GetConformer().GetPositions(), dtype=np.float64)
    out = {}
    for d in donors:
        out[d] = [pos[n.GetIdx()] for n in molh.GetAtomWithIdx(d).GetNeighbors()
                  if n.GetAtomicNum() == 1]
    return out


# ── 단백질 유형 ──────────────────────────────────────────────────────────────
def protein_sites(atoms, chains):
    """수용체 체인 + 물 + 금속에서 상호작용 자리를 모읍니다."""
    import numpy as np
    import gemmi
    cs = set(chains)
    heavy_xyz, heavy_polar = [], []
    donors = []      # (xyz, antecedent_xyz or None)
    acceptors = []   # xyz
    residues = {}    # (chain, seq, comp) -> {atomname: xyz}
    waters, metals, cation_xyz = [], [], []
    for r in atoms:
        el = str(r.get('type_symbol') or '').upper()
        if gemmi.Element(el).atomic_number <= 1:
            continue
        xyz = np.asarray(c41.xyz_of(r), dtype=np.float64)
        comp = str(r.get('label_comp_id') or '').upper()
        chain = str(r.get('label_asym_id'))
        if comp in WATER:
            waters.append(xyz)
            continue
        if gemmi.Element(el).is_metal:
            metals.append(xyz)
            continue
        if chain not in cs:
            continue
        name = str(r.get('label_atom_id') or '')
        key = (chain, str(r.get('label_seq_id')), comp)
        residues.setdefault(key, {})[name] = xyz
        heavy_xyz.append(xyz)
        heavy_polar.append(el in ('N', 'O'))
    rings = []
    for (chain, seq, comp), names in residues.items():
        if comp in AROMATIC_RINGS:
            for ring in AROMATIC_RINGS[comp]:
                if all(n in names for n in ring):
                    rings.append(np.asarray([names[n] for n in ring]))
        if comp in CATION_CENTERS and CATION_CENTERS[comp] in names:
            cation_xyz.append(names[CATION_CENTERS[comp]])
        if comp in AMINO or comp not in WATER:
            # 주쇄
            if 'N' in names and comp != 'PRO':
                donors.append((names['N'], names.get('CA')))
            for n in BACKBONE_ACCEPTOR:
                if n in names:
                    acceptors.append(names[n])
            for n, ant in SIDE_DONOR.get(comp, {}).items():
                if n in names:
                    donors.append((names[n], names.get(ant)))
            for n in SIDE_ACCEPTOR.get(comp, set()):
                if n in names:
                    acceptors.append(names[n])
    for w in waters:
        donors.append((w, None))
        acceptors.append(w)
    return {'heavy_xyz': (np.asarray(heavy_xyz) if heavy_xyz else np.zeros((0, 3))),
            'heavy_polar': np.asarray(heavy_polar, dtype=bool),
            'donors': donors, 'acceptors': acceptors, 'rings': rings,
            'cations': cation_xyz, 'metals': metals, 'waters': waters}


# ── feature ──────────────────────────────────────────────────────────────────
def interactions_of(tpl, xyz, hcoords, prot):
    import numpy as np
    out = {}
    lig_xyz = xyz
    P = prot['heavy_xyz']
    # 수소결합 — 리간드 공여체 -> 단백질 받개 (D–H···A)
    hb_angles = []
    n_ld = n_la = 0
    acc = np.asarray(prot['acceptors']) if prot['acceptors'] else np.zeros((0, 3))
    for d in tpl['donors']:
        if not len(acc):
            break
        dist = np.linalg.norm(acc - lig_xyz[d], axis=1)
        for j in np.where(dist <= HBOND_DIST)[0]:
            best = 0.0
            for h in hcoords.get(d, []):
                best = max(best, angle_deg(lig_xyz[d], h, acc[j]))
            if not hcoords.get(d):
                best = 180.0        # 수소 못 붙인 공여체는 거리만 (드묾)
            if best >= HBOND_ANGLE_H:
                hb_angles.append(best); n_ld += 1
    # 단백질 공여체 -> 리간드 받개 (X–D···A, 근사)
    for i in tpl['acceptors']:
        for dxyz, ant in prot['donors']:
            dd = float(np.linalg.norm(dxyz - lig_xyz[i]))
            if dd > HBOND_DIST:
                continue
            if ant is None:
                ang = 180.0
            else:
                ang = angle_deg(ant, dxyz, lig_xyz[i])
            if ang >= HBOND_ANGLE_X:
                hb_angles.append(ang); n_la += 1
    out['int_hbond_count'] = len(hb_angles)
    out['int_hbond_best_angle'] = (max(hb_angles) if hb_angles else None)
    out['int_hbond_lig_donor_count'] = n_ld
    out['int_hbond_lig_acceptor_count'] = n_la
    # 방향족 고리
    lig_rings = [ring_geom(lig_xyz[r]) for r in tpl['rings']]
    prot_rings = [ring_geom(r) for r in prot['rings']]
    near_rings = [pr for pr in prot_rings
                  if lig_rings and min(np.linalg.norm(pr[0] - lr[0]) for lr in lig_rings) <= PROT_RING_SEARCH]
    out['int_prot_arom_rings_8A'] = len(near_rings)
    stacks = []
    for lc, ln in lig_rings:
        for pc, pn in near_rings:
            d = float(np.linalg.norm(pc - lc))
            if d > PISTACK_DIST:
                continue
            ang = plane_angle(ln, pn)
            v = pc - lc
            offset = float(np.linalg.norm(v - (v @ ln) * ln))
            if (ang <= PISTACK_F2F_ANGLE and offset <= PISTACK_F2F_OFFSET) or \
               (PISTACK_E2F_LO <= ang <= PISTACK_E2F_HI):
                stacks.append(d)
    out['int_pi_stack_count'] = len(stacks)
    out['int_pi_stack_min_dist'] = (min(stacks) if stacks else None)
    # 양이온-π (양방향)
    cp = 0
    for ci in tpl['cations']:
        for pc, pn in near_rings:
            v = lig_xyz[ci] - pc
            d = float(np.linalg.norm(v))
            if d <= CATIONPI_DIST and plane_angle(pn, v / (d + 1e-12)) <= CATIONPI_ANGLE:
                cp += 1
    for cxyz in prot['cations']:
        for lc, ln in lig_rings:
            v = cxyz - lc
            d = float(np.linalg.norm(v))
            if d <= CATIONPI_DIST and plane_angle(ln, v / (d + 1e-12)) <= CATIONPI_ANGLE:
                cp += 1
    out['int_cation_pi_count'] = cp
    # 할로겐 결합: 단백질 O/N/S 받개(받개 목록 + S)
    hx = 0
    if tpl['halogens'] and len(P):
        for c_idx, x_idx in tpl['halogens']:
            dist = np.linalg.norm(P - lig_xyz[x_idx], axis=1)
            for j in np.where(dist <= HALOGEN_DIST)[0]:
                if not prot['heavy_polar'][j]:
                    continue
                if angle_deg(lig_xyz[c_idx], lig_xyz[x_idx], P[j]) >= HALOGEN_ANGLE:
                    hx += 1
    out['int_halogen_bond_count'] = hx
    # 금속 배위
    mc = 0
    metals = prot['metals']
    near_metal = 0
    if metals:
        M = np.asarray(metals)
        dmin = np.min(np.linalg.norm(M[:, None, :] - lig_xyz[None, :, :], axis=2), axis=1)
        near_metal = int((dmin <= 6.0).sum())
        for i in tpl['metal_ligands']:
            if np.any(np.linalg.norm(M - lig_xyz[i], axis=1) <= METAL_DIST):
                mc += 1
    out['int_metal_coord_count'] = mc
    out['int_metals_6A'] = near_metal
    # 매몰된 짝 없는 극성 원자
    unsat = 0
    if len(P):
        for i in tpl['polar']:
            dist = np.linalg.norm(P - lig_xyz[i], axis=1)
            buried = int((dist <= BURIED_RADIUS).sum()) >= BURIED_NEIGHBORS
            if not buried:
                continue
            partner = bool(np.any(dist[prot['heavy_polar']] <= UNSAT_DIST)) if prot['heavy_polar'].any() else False
            if not partner and prot['waters']:
                W = np.asarray(prot['waters'])
                partner = bool(np.any(np.linalg.norm(W - lig_xyz[i], axis=1) <= UNSAT_DIST))
            if not partner:
                unsat += 1
    out['int_buried_polar_unsat'] = unsat
    out['int_lig_donors'] = len(tpl['donors'])
    out['int_lig_acceptors'] = len(tpl['acceptors'])
    out['int_lig_arom_rings'] = len(tpl['rings'])
    out['int_lig_cations'] = len(tpl['cations'])
    out['int_lig_halogens'] = len(tpl['halogens'])
    out['int_lig_polar'] = len(tpl['polar'])
    return out


# ── 시스템 처리 (41·42번과 같은 뼈대) ────────────────────────────────────────
def blank_row(p, status, reason=None):
    row = {k: p[k] for k in KEYS}
    row.update({'pose_id': c41.pose_id_of(p), 'schema_version': VERSION,
                'status': status, 'skip_reasons_json': audit.encoded([reason] if reason else []),
                'error_message': None})
    row.update(dict.fromkeys(FEATURES + DIAGNOSTICS))
    return row


def process_system(system, poses, entities, ligand_entity, max_bytes, timing):
    import numpy as np
    poses = sorted(poses, key=lambda p: (p['model'], int(p['seed']), int(p['sample'])))
    rows = [blank_row(p, 'pending') for p in poses]
    smiles = ((ligand_entity or {}).get('canonical_smiles')
              or (ligand_entity or {}).get('smiles'))
    if not smiles:
        for r in rows:
            r.update(status='skipped', skip_reasons_json=audit.encoded(['no_template_smiles']))
        return rows
    if isinstance(entities, tuple) and entities and entities[0] == 'error':
        for r in rows:
            r.update(status='skipped', skip_reasons_json=audit.encoded(['input_inspect_error']),
                     error_message=str(entities[1])[:300])
        return rows
    try:
        tpl = ligand_template(smiles)
    except Exception as exc:
        for r in rows:
            r.update(status='error', error_message=f'template: {type(exc).__name__}: {exc}'[:300])
        return rows
    cache = {}
    system_skip = None
    for k, p in enumerate(poses):
        r = rows[k]
        if system_skip:
            r.update(status='skipped', skip_reasons_json=audit.encoded(system_skip))
            continue
        t0 = time.perf_counter()
        try:
            atoms = c41.read_atom_rows(p['input_path'], p.get('file_size_bytes'),
                                       p.get('file_mtime_ns'), max_bytes)
            gen = p['model']
            reused, coords = False, None
            if gen in cache:
                chain, comp, name_to_t, rchains = cache[gen]
                coords = c41.ligand_coords_by_name(atoms, chain, comp, name_to_t, tpl['n'])
                reused = coords is not None
            if coords is None:
                t1 = time.perf_counter()
                rec_rows, lig_rows, mapping_entry, reasons, _sha = full.map_pose(
                    p['input_path'], p.get('file_size_bytes'), p.get('file_mtime_ns'),
                    entities, ligand_entity, max_bytes)
                timing['map_pose_s'] += time.perf_counter() - t1
                timing['map_pose_n'] += 1
                if reasons:
                    r.update(status='skipped', skip_reasons_json=audit.encoded(reasons))
                    if set(reasons) & c41.SYSTEM_LEVEL_SKIP:
                        system_skip = list(reasons)
                    continue
                if not mapping_entry.get('atom_mapping'):
                    r.update(status='skipped', skip_reasons_json=audit.encoded(
                        [f"mapping:{mapping_entry.get('ligand_status')}"]))
                    continue
                if len(mapping_entry['atom_mapping']) != tpl['n']:
                    r.update(status='skipped', skip_reasons_json=audit.encoded(['mapping_partial']))
                    continue
                chain, comp, name_to_t = c41.ligand_template_from_mapping(atoms, mapping_entry)
                rchains = c41.receptor_chains_from_rows(atoms, rec_rows)
                if gen not in cache:
                    cache[gen] = (chain, comp, name_to_t, rchains)
                coords = c41.ligand_coords_from_mapping(atoms, mapping_entry, tpl['n'])
            t2 = time.perf_counter()
            prot = protein_sites(atoms, rchains)
            # 본실행(292923)에서 1 pose 가 RDKit 수소 부가에서 "Invariant Violation" 으로
            # 죽었다. 수소를 못 붙이면 리간드 공여체 각도만 거리 기준으로 두고 나머지는 살립니다.
            try:
                hcoords = ligand_hydrogens(tpl['mol'], coords, tpl['donors']) if tpl['donors'] else {}
            except Exception:
                hcoords = {}
            vals = interactions_of(tpl, coords, hcoords, prot)
            timing['compute_s'] += time.perf_counter() - t2
            r.update(vals)
            r['int_mapping_reused'] = bool(reused)
            r['status'] = 'computed'
        except Exception as exc:
            r.update(status='error', error_message=f'{type(exc).__name__}: {exc}'[:300])
        finally:
            timing['read_s'] += time.perf_counter() - t0
    return rows


def run_shard(args):
    import pandas as pd
    out = c41.ensure_dir(BASE / OUT_KIND / (OUT_BASE + (f'_{args.tag}' if args.tag else '')))
    shards = c41.ensure_dir(out / 'shards')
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
        print(f'SHARD {args.shard_index}: 불완전 샤드 제거 후 재생성합니다.', flush=True)
    started = time.perf_counter()
    max_bytes = args.max_cif_mib * 1024 ** 2
    by_system = c41.load_index_systems(args.index_run)
    all_systems = c41.select_systems(sorted(by_system), args.max_systems)
    my_systems = [s for i, s in enumerate(all_systems) if i % args.num_shards == args.shard_index]
    ligand_entity = {}
    with (args.roles_run / 'input_entities.csv').open(newline='', encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            if r.get('input_kind') == 'ligand':
                ligand_entity.setdefault(r['system_id'], r)
    print(f'SHARD {args.shard_index}/{args.num_shards}: 시스템 {len(my_systems)}개', flush=True)
    rows, status_counter, timing = [], Counter(), Counter()
    for n_done, system in enumerate(my_systems, start=1):
        try:
            meta_src = by_system[system][0]
            meta = {'manifest_path': meta_src['manifest_path'],
                    'manifest_sha256': meta_src['manifest_sha256']}
            _r, ents, _d = roles.inspect_input(system, meta, max_bytes, 30)
        except Exception as exc:
            ents = ('error', f'{type(exc).__name__}: {exc}')
        sys_rows = process_system(system, by_system[system], ents, ligand_entity.get(system),
                                  max_bytes, timing)
        rows.extend(sys_rows)
        for r in sys_rows:
            status_counter[r['status']] += 1
        if n_done % 5 == 0 or n_done == len(my_systems):
            el = time.perf_counter() - started
            print(f'SHARD {args.shard_index}: 시스템 {n_done}/{len(my_systems)} ({el:.0f}s, '
                  f'읽기+전체 {timing["read_s"]:.0f}s, 매핑 {timing["map_pose_n"]}회 '
                  f'{timing["map_pose_s"]:.0f}s, 유형·기하 {timing["compute_s"]:.0f}s)', flush=True)
    c41.write_parquet(shard_path, pd.DataFrame(rows))
    helper.write_json(done_marker, {
        'shard_index': args.shard_index, 'num_shards': args.num_shards,
        'systems': len(my_systems), 'poses': len(rows), 'status_counts': dict(status_counter),
        'timing': dict(timing), 'elapsed_seconds': time.perf_counter() - started})
    print('SHARD STATUS:', 'OK' if status_counter.get('error', 0) == 0 else 'HAS_ERRORS', flush=True)
    print('SHARD POSES:', len(rows), '| COMPUTED:', status_counter.get('computed', 0),
          '| SKIPPED:', status_counter.get('skipped', 0),
          '| ERRORS:', status_counter.get('error', 0), flush=True)
    return 0


def run_merge(args):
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
    c41.write_parquet(out / 'interaction_features.parquet', merged)
    idx_total = 0
    for batch in pq.ParquetFile(args.index_run / 'pose_index.parquet').iter_batches(
            batch_size=50000, columns=['status'], use_threads=False):
        idx_total += sum(1 for s in batch.column('status').to_pylist() if s == 'ok')
    status_counter = Counter(merged['status'])
    computed = merged[merged['status'] == 'computed']
    variance, nulls, nonzero = {}, {}, {}
    if len(computed):
        g = computed.groupby('system_id')
        for f in FEATURES:
            nun = g[f].nunique(dropna=True)
            variance[f] = {'constant_share': round(float((nun <= 1).mean()), 4)}
            nulls[f] = round(float(computed[f].isna().mean()), 4)
            nonzero[f] = round(float((computed[f].fillna(0) != 0).mean()), 4)
    worst = max((v['constant_share'] for v in variance.values()), default=0.0)
    skip_reasons = Counter()
    for s in merged.loc[merged['status'] == 'skipped', 'skip_reasons_json']:
        for reason in json.loads(s or '[]'):
            skip_reasons[reason] += 1
    errs = Counter(str(e)[:60] for e in merged.loc[merged['status'] == 'error', 'error_message'])
    audit.save_csv(out / 'pose_status.csv',
                   merged[[*KEYS, 'pose_id', 'status', 'skip_reasons_json', 'error_message']]
                   .to_dict('records'),
                   (*KEYS, 'pose_id', 'status', 'skip_reasons_json', 'error_message'))
    helper.write_json(out / 'feature_spec.json', specification())
    report = {
        'version': VERSION, 'mode': 'merge', 'output_dir': str(out),
        'shards_merged': len(files), 'poses_merged': int(len(merged)),
        'index_ok_poses': idx_total, 'completeness_ok': bool(len(merged) == idx_total),
        'status_counts': dict(status_counter), 'skip_reasons': dict(skip_reasons),
        'error_messages': dict(errs.most_common(8)),
        'null_share': nulls, 'nonzero_share': nonzero,
        'within_system_variance': variance,
        'within_system_variance_worst_constant_share': round(float(worst), 4),
        'summary': {f: {'mean': (round(float(computed[f].mean()), 4) if computed[f].notna().any() else None),
                        'median': (round(float(computed[f].median()), 4) if computed[f].notna().any() else None)}
                    for f in FEATURES} if len(computed) else {},
        'elapsed_seconds': time.perf_counter() - started}
    helper.write_json(out / 'merge_report.json', report)
    ok = report['completeness_ok'] or args.allow_partial
    helper.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': 'INTERACTION_COMPLETE' if ok else 'INCOMPLETE',
        'output_dir': str(out), 'poses': int(len(merged)), 'index_ok_poses': idx_total,
        'computed': status_counter.get('computed', 0),
        'worst_constant_share': round(float(worst), 4)})
    print('MERGE:', 'OK' if ok else 'INCOMPLETE', '| poses', len(merged), '/', idx_total,
          '| computed', status_counter.get('computed', 0),
          '| skipped', status_counter.get('skipped', 0),
          '| errors', status_counter.get('error', 0), flush=True)
    print('feature 별 null / 0 아닌 비율 / 시스템 내 상수 비율:', flush=True)
    for f in FEATURES:
        if f in variance:
            print(f"  {f:26s} null {nulls[f]:.4f}  nonzero {nonzero[f]:.4f}  상수 {variance[f]['constant_share']:.4f}", flush=True)
    print('skip 사유:', dict(skip_reasons.most_common(8)), flush=True)
    if errs:
        print('오류 메시지:', dict(errs.most_common(5)), flush=True)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description='상호작용 유형·기하 feature 추출(샤드) / 병합')
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--num-shards', type=int, default=200)
    parser.add_argument('--shard-index', type=int, default=None)
    parser.add_argument('--index-run', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--roles-run', type=Path, default=DEFAULT_ROLES)
    parser.add_argument('--max-systems', type=int, default=None)
    parser.add_argument('--max-cif-mib', type=int, default=128)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--tag', type=str, default=None)
    args = parser.parse_args()
    args.index_run = args.index_run.absolute()
    args.roles_run = args.roles_run.absolute()
    if args.merge:
        sys.exit(run_merge(args))
    if args.shard_index is None:
        env = os.environ.get('SLURM_ARRAY_TASK_ID')
        if env is None:
            parser.error('샤드 인덱스가 필요합니다(--shard-index 또는 SLURM_ARRAY_TASK_ID).')
        args.shard_index = int(env)
    if not (0 <= args.shard_index < args.num_shards):
        parser.error('shard-index 가 num-shards 범위를 벗어났습니다.')
    sys.exit(run_shard(args))


if __name__ == '__main__':
    main()
