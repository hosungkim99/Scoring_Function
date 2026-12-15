#!/usr/bin/env python3
"""feature 추가 (b) — 물리적 타당성. 리간드 pose 가 화학적으로 멀쩡한가.

**왜** (Buttenschoen 2024, PoseBusters)

    RMSD 가 좋아도 결합각·평면성·입체화학이 깨진 pose 가 DL 도킹 출력에 흔합니다.
    우리 anchor 에 `lig_bond_len_max_A`가 4위(+0.014)로 들어간 것이 이 신호의 존재
    증거인데, 그게 전부였습니다 — 결합 길이·충돌만 있고 각도·평면성·입체·비틀림·
    에너지가 없습니다. 이 스크립트가 그 공백을 메웁니다.

**도구를 안 쓰고 RDKit 으로 직접 구현한 이유**

    PoseBusters 의 검사는 전부 RDKit 위에 얹힌 얇은 코드입니다. 서버 환경에 패키지를
    더 깔지 않고, 어떤 경계·허용폭을 썼는지를 이 파일 안에 못 박아 두는 쪽이 재현에
    낫습니다. 경계값은 PoseBusters 기본값을 따릅니다(아래 상수).

**입력은 41번과 같습니다** — 06 원자 대응으로 템플릿 SMILES 순서로 맞춘 좌표.
    41번의 읽기·매핑 재사용 코드를 그대로 import 합니다. 템플릿 분자에 관찰 좌표를
    conformer 로 붙이면 RDKit 의 결합 그래프·고리·입체 정보가 전부 따라옵니다.

**feature 8개** (pose 마다 다릅니다)

    val_angle_dev_rms          결합각(1-3 거리)의 거리기하 중앙값 대비 상대 편차 RMS
    val_aromatic_flat_max      방향족 고리 원자의 평면 이탈 최대 (Å). 고리 없으면 null
    val_double_bond_flat_max   sp2–sp2 비고리 이중결합(C=C·C=N·C=O, S·P 제외) 주변 원자의 평면 이탈 최대 (Å). 없으면 null
    val_stereo_mismatch        템플릿과 다른 키랄 중심 + 이중결합 E/Z 수. **자기동형 전부 중 최소**
    val_nonbond_min_ratio      위상 거리 >= 3 인 원자쌍의 (거리 / 거리기하 하한) 최소. 1 미만 = 분자 내 충돌
    val_vdw_overlap_frac       단백질 중원자와 vdW 반경 합의 CLASH_SCALE 배보다 가까운 리간드 원자 비율
    val_torsion_energy         MMFF 비틀림 항만의 에너지 (kcal/mol). 수소는 붙여서 최적화
    val_strain_energy          E(pose, 수소만 완화) − E(자유 완화 후). 변형 에너지 (kcal/mol)

**진단 열** (feature 아님)
    val_bond_viol_frac, val_angle_viol_frac, val_nonbond_lower_viol_frac,
    val_energy_pose, val_energy_relaxed, val_mmff_ok,
    val_n_aromatic_rings, val_n_double_bonds, val_n_chiral_centers, val_mapping_reused

**표본(20 시스템, 2026-11-10)에서 고친 것 — 본실행 전**
    · 이중결합 평면성이 중앙 1.19Å 로 나왔다. S=O·P=O 가 SMILES 상 이중결합이라 들어갔는데
      S·P 는 사면체다. sp2–sp2 이고 양끝이 C 또는 N 인 결합으로 제한했다.
    · 입체 불일치 평균 0.61 로 높았다. 06 매핑은 대칭 원자 중 하나를 임의로 고르는데
      그래프 대칭은 입체를 보존하지 않는다(프로키랄). 41번과 같은 자기동형 목록에 대해
      불일치를 세고 **최소**를 쓴다 — 대칭 재명명으로 없앨 수 있는 불일치는 진짜가 아니다.
    · 각도 위반 비율·비결합 하한 위반 비율이 거의 0 으로 상수였다(±25% 가 co-folding 에
      너무 느슨). 문턱 비율 대신 연속값(상대 편차 RMS, 하한 대비 최소 비율)으로 바꿨다.
      비율 둘은 진단 열로 남긴다.

**수소**: co-folding 출력엔 수소가 없습니다. 에너지 둘은 RDKit AddHs(addCoords) 로 붙인 뒤
    **중원자를 고정하고 수소만 먼저 최적화**해 수소 배치 오차가 에너지를 지배하지 않게 합니다.

**GT 를 쓰지 않습니다.** 라벨을 읽지 않으며 4,603 시스템 전부 처리합니다.

출력: out/validity/42_run_validity[_TAG]/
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

# 41번(같은 폴더)을 통해 20·19·…·03번을 불러옵니다. 읽기·매핑 재사용·샤드 코드를 공유합니다.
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
sf = full.sf          # 11번 — vdW 반경표

VERSION = 'validity_0.1.0'
OUT_KIND = 'validity'
OUT_BASE = '42_run_validity'
BASE = c41.BASE
DEFAULT_INDEX = c41.DEFAULT_INDEX
DEFAULT_ROLES = c41.DEFAULT_ROLES
KEYS = c41.KEYS
# ── 사전 등록 상수 (PoseBusters 기본값을 따름) ──────────────────────────────
BOND_TOL = 0.25        # 결합 길이: 하한×(1−0.25) ~ 상한×(1+0.25) 밖이면 위반
ANGLE_TOL = 0.25       # 결합각(1-3 거리): 같은 식
CLASH_TOL = 0.20       # 분자 내 비결합쌍: 하한×(1−0.20) 아래면 충돌
CLASH_SCALE = 0.80     # 단백질-리간드: 거리 < 0.80×(r_i + r_j) 이면 겹침
FLAT_THRESHOLD = 0.25  # 평면 이탈 진단용 문턱 (Å). feature 는 연속값
MMFF_H_ITERS = 200     # 수소만 최적화 반복
MMFF_RELAX_ITERS = 500 # 자유 완화 반복
DEFAULT_RADIUS = 1.8
HYPERVALENT = ('S', 'P', 'Se', 'As', 'Te')   # 형식 이중결합이 평면을 만들지 않는 중심
FEATURES = ('val_angle_dev_rms', 'val_aromatic_flat_max', 'val_double_bond_flat_max',
            'val_stereo_mismatch', 'val_nonbond_min_ratio', 'val_vdw_overlap_frac',
            'val_torsion_energy', 'val_strain_energy')
DIAGNOSTICS = ('val_bond_viol_frac', 'val_angle_viol_frac', 'val_nonbond_lower_viol_frac',
               'val_energy_pose', 'val_energy_relaxed', 'val_mmff_ok',
               'val_n_aromatic_rings', 'val_n_double_bonds', 'val_n_chiral_centers',
               'val_aromatic_flat_viol', 'val_stereo_mismatch_raw', 'val_mapping_reused')


def feature_definitions():
    return {
        'val_angle_dev_rms': {'unit': 'ratio', 'definition': '위상 거리 2 인 원자쌍(결합각)에서 |d − (하한+상한)/2| / ((하한+상한)/2) 의 RMS.'},
        'val_aromatic_flat_max': {'unit': 'angstrom', 'definition': '방향족 고리마다 최소제곱 평면을 맞추고 원자 이탈의 최대값. 전 고리 중 최대. 고리 없으면 null.'},
        'val_double_bond_flat_max': {'unit': 'angstrom', 'definition': 'sp2–sp2 비고리 이중결합(C=C·C=N·C=O. S·P·Se·As·Te 중심은 제외)의 두 원자와 그 이웃(최대 6원자) 평면 이탈 최대. 없으면 null.'},
        'val_stereo_mismatch': {'unit': 'count', 'definition': '템플릿 SMILES 의 키랄 중심(R/S)과 이중결합(E/Z) 중 3D 에서 다르게 나온 수. 템플릿 자기동형 전부 중 최소.'},
        'val_nonbond_min_ratio': {'unit': 'ratio', 'definition': '위상 거리 >= 3 인 쌍의 d / 거리기하 하한 최소값. 1 미만이면 분자 내 충돌.'},
        'val_vdw_overlap_frac': {'unit': 'ratio', 'definition': f'단백질 중원자와 거리 < {CLASH_SCALE}×(vdW 반경 합)인 리간드 중원자 비율.'},
        'val_torsion_energy': {'unit': 'kcal/mol', 'definition': 'MMFF94 비틀림 항만 켠 에너지. 수소 부가 후 중원자 고정·수소 최적화 상태에서.'},
        'val_strain_energy': {'unit': 'kcal/mol', 'definition': 'E(pose, 수소만 완화) − E(자유 완화). 리간드 변형 에너지.'},
    }


def specification():
    return {
        'schema_version': VERSION,
        'scope': '템플릿 SMILES 에 관찰 좌표를 붙인 리간드의 물리적 타당성(category 9).',
        'features': feature_definitions(),
        'diagnostics': {
            'val_bond_viol_frac': f'결합 길이가 하한×{1-BOND_TOL:.2f}~상한×{1+BOND_TOL:.2f} 밖인 비율(기존 lig_bond_len_* 와 겹쳐 feature 에서 제외).',
            'val_angle_viol_frac': f'결합각(1-3)이 하한×{1-ANGLE_TOL:.2f}~상한×{1+ANGLE_TOL:.2f} 밖인 비율. 표본에서 거의 0 이라 진단으로 내림.',
            'val_nonbond_lower_viol_frac': f'위상 거리 >= 3 쌍 중 하한×{1-CLASH_TOL:.2f} 아래 비율. 표본에서 거의 0 이라 진단으로 내림.',
            'val_stereo_mismatch_raw': '06 매핑 그대로(자기동형 최소 없이) 센 불일치. feature 와의 차이가 대칭 재명명으로 사라진 몫.',
            'val_energy_pose': 'MMFF94 전체 에너지, 수소만 완화 (kcal/mol).',
            'val_energy_relaxed': 'MMFF94 전체 에너지, 자유 완화 후 (kcal/mol).',
            'val_mmff_ok': 'MMFF 파라미터가 전부 있었는지. 없으면 에너지 둘은 null.',
            'val_aromatic_flat_viol': f'평면 이탈 > {FLAT_THRESHOLD}Å 인 방향족 고리 수.'},
        'method': {
            'template': '06 원자 대응으로 템플릿 SMILES 분자에 관찰 좌표를 conformer 로 부착. 41번과 같은 읽기·매핑 재사용.',
            'bounds': 'RDKit rdDistGeom.GetMoleculeBoundsMatrix 의 하한·상한(거리기하). 시스템당 1회.',
            'planes': '최소제곱 평면(SVD). 이탈 = 원자-평면 거리.',
            'stereo': 'Chem.AssignStereochemistryFrom3D 로 키랄 R/S 비교. 이중결합은 stereo atoms 의 이면각으로 cis/trans 판정해 템플릿 E/Z 와 비교.',
            'energy': 'AddHs(addCoords) -> 중원자 고정 MMFF 최소화(수소만) -> E_pose; 비틀림 항만 켠 ff 로 E_torsion; 자유 최소화 -> E_relaxed.',
            'protein': '수용체 체인의 중원자 전부(41번과 같은 체인 결정). vdW 반경은 11번 표.'},
        'gt': 'GT·라벨 미사용.',
        'limitations': [
            '수소는 RDKit 이 붙인 것이라 실제 양성자화 상태와 다를 수 있다. 에너지 둘은 그 영향을 받는다.',
            'MMFF 파라미터가 없는 원소(일부 금속·붕소 등)는 에너지가 null 이다.',
            '거리기하 하한·상한은 템플릿 위상에서 나오므로 템플릿이 틀리면 전부 틀린다(06 매핑 전제).'],
    }


# ── 기하 검사 ────────────────────────────────────────────────────────────────
def plane_max_deviation(xyz):
    """최소제곱 평면에서 점들의 최대 거리."""
    import numpy as np
    if xyz.shape[0] < 4:
        return 0.0
    c = xyz - xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    normal = vt[-1]
    return float(np.abs(c @ normal).max())


def template_info(smiles):
    """템플릿 분자와 시스템당 1회 계산하는 정보(거리기하 경계, 위상 거리, 고리, 입체)."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom
    mol, _ = mp.template_from_smiles(smiles)
    n = mol.GetNumAtoms()
    bounds = rdDistGeom.GetMoleculeBoundsMatrix(mol)      # 상삼각 = 상한, 하삼각 = 하한
    upper = np.triu(bounds, 1)
    lower = np.tril(bounds, -1).T
    upper = upper + upper.T
    lower = lower + lower.T
    topo = Chem.GetDistanceMatrix(mol)
    arom_rings = [list(r) for r in mol.GetRingInfo().AtomRings()
                  if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    dbl = []
    sp2 = Chem.HybridizationType.SP2
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.GetIsAromatic() or b.IsInRing():
            continue
        a_at, c_at = b.GetBeginAtom(), b.GetEndAtom()
        # S=O·P=O 같은 사면체 중심의 형식 이중결합은 평면이 아니므로 제외합니다.
        # C=C·C=N·C=O(카보닐·아마이드) 는 포함합니다.
        if a_at.GetHybridization() != sp2 or c_at.GetHybridization() != sp2:
            continue
        if a_at.GetSymbol() in HYPERVALENT or c_at.GetSymbol() in HYPERVALENT:
            continue
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        group = {a, c}
        group |= {nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors()}
        group |= {nb.GetIdx() for nb in mol.GetAtomWithIdx(c).GetNeighbors()}
        if len(group) >= 4:
            dbl.append(sorted(group))
    # 이중결합 E/Z 는 키랄 중심 탐지보다 **먼저** 모읍니다 — 새 입체 구현
    # (useLegacyImplementation=False)이 STEREOE/Z 를 STEREOTRANS/CIS 로 바꿔 놓기 때문입니다.
    # 둘 다 "stereo atoms 가 trans 냐 cis 냐"이므로 같은 뜻으로 읽습니다.
    trans_like = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
    cis_like = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
    ez = []
    for b in mol.GetBonds():
        st = b.GetStereo()
        if st in trans_like or st in cis_like:
            sa = list(b.GetStereoAtoms())
            if len(sa) == 2:
                ez.append((sa[0], b.GetBeginAtomIdx(), b.GetEndAtomIdx(), sa[1],
                           'E' if st in trans_like else 'Z'))
    chiral = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False,
                                            useLegacyImplementation=False))
    elements = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    radii = np.asarray([sf.VDW_RADII.get(e, DEFAULT_RADIUS) for e in elements], dtype=np.float64)
    # 입체 비교용 자기동형(41번과 같은 목록). 첫 원소는 항등.
    perms, truncated, _ = c41.automorphisms(smiles)
    return {'mol': mol, 'n': n, 'upper': upper, 'lower': lower, 'topo': topo,
            'arom_rings': arom_rings, 'double_groups': dbl, 'chiral': chiral, 'ez': ez,
            'radii': radii, 'perms': perms, 'perms_truncated': truncated}


def stereo_mismatch(info, xyz):
    """주어진 좌표(템플릿 순서)에서 키랄 R/S + E/Z 불일치 수."""
    from rdkit import Chem
    mismatch = 0
    if info['chiral']:
        m3 = with_conformer(info['mol'], xyz)
        Chem.AssignStereochemistryFrom3D(m3, replaceExistingTags=True)
        got = dict(Chem.FindMolChiralCenters(m3, includeUnassigned=True,
                                             useLegacyImplementation=False))
        for idx, label in info['chiral'].items():
            if got.get(idx) != label:
                mismatch += 1
    for a, b, c, d4, want in info['ez']:
        ang_deg = abs(dihedral(xyz[a], xyz[b], xyz[c], xyz[d4]))
        seen = 'E' if ang_deg > 90.0 else 'Z'
        if seen != want:
            mismatch += 1
    return int(mismatch)


def with_conformer(mol, xyz):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, (x, y, z) in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    m.AddConformer(conf, assignId=True)
    return m


def dihedral(p0, p1, p2, p3):
    import numpy as np
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    m1 = np.cross(n1, b1 / (np.linalg.norm(b1) + 1e-12))
    x, y = float(n1 @ n2), float(m1 @ n2)
    return math.degrees(math.atan2(y, x))


def energies(mol3d, do_energy):
    """수소를 붙여 (E_pose, E_torsion, E_relaxed, mmff_ok)."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    if not do_energy:
        return None, None, None, None
    molh = Chem.AddHs(mol3d, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(molh)
    if props is None:
        return None, None, None, False
    heavy = [a.GetIdx() for a in molh.GetAtoms() if a.GetAtomicNum() > 1]
    ff = AllChem.MMFFGetMoleculeForceField(molh, props)
    for i in heavy:
        ff.AddFixedPoint(i)
    ff.Minimize(maxIts=MMFF_H_ITERS)
    e_pose = float(ff.CalcEnergy())
    pos = molh.GetConformer().GetPositions()
    # 비틀림 항만
    pt = AllChem.MMFFGetMoleculeProperties(molh)
    for setter in ('SetMMFFBondTerm', 'SetMMFFAngleTerm', 'SetMMFFStretchBendTerm',
                   'SetMMFFOopTerm', 'SetMMFFVdWTerm', 'SetMMFFEleTerm'):
        getattr(pt, setter)(False)
    pt.SetMMFFTorsionTerm(True)
    ff_t = AllChem.MMFFGetMoleculeForceField(molh, pt)
    e_tors = float(ff_t.CalcEnergy(pos.flatten().tolist()))
    # 자유 완화
    ff2 = AllChem.MMFFGetMoleculeForceField(molh, props)
    ff2.Minimize(maxIts=MMFF_RELAX_ITERS)
    e_relaxed = float(ff2.CalcEnergy())
    return e_pose, e_tors, e_relaxed, True


def validity_of(info, xyz, rec_xyz, rec_radii, do_energy):
    """한 pose 의 feature 8개 + 진단."""
    import numpy as np
    from rdkit import Chem
    n = info['n']
    D = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(axis=2))
    topo = info['topo']
    iu = np.triu_indices(n, 1)
    d, lo, up, t = D[iu], info['lower'][iu], info['upper'][iu], topo[iu]
    bond = t == 1
    ang = t == 2
    nonb = t >= 3
    out = {}
    out['val_bond_viol_frac'] = (float(((d < lo * (1 - BOND_TOL)) | (d > up * (1 + BOND_TOL)))[bond].mean())
                                 if bond.any() else None)
    out['val_angle_viol_frac'] = (float(((d < lo * (1 - ANGLE_TOL)) | (d > up * (1 + ANGLE_TOL)))[ang].mean())
                                  if ang.any() else None)
    if ang.any():
        mid = 0.5 * (lo[ang] + up[ang])
        rel = np.abs(d[ang] - mid) / np.where(mid > 0, mid, 1.0)
        out['val_angle_dev_rms'] = float(np.sqrt((rel ** 2).mean()))
    else:
        out['val_angle_dev_rms'] = None
    out['val_nonbond_lower_viol_frac'] = (float((d < lo * (1 - CLASH_TOL))[nonb].mean())
                                          if nonb.any() else 0.0)
    if nonb.any():
        lo_nb = lo[nonb]
        ratio = d[nonb] / np.where(lo_nb > 0, lo_nb, np.nan)
        out['val_nonbond_min_ratio'] = (float(np.nanmin(ratio)) if np.isfinite(ratio).any() else None)
    else:
        out['val_nonbond_min_ratio'] = None
    # 평면성
    arom = [plane_max_deviation(xyz[r]) for r in info['arom_rings']]
    out['val_n_aromatic_rings'] = len(arom)
    out['val_aromatic_flat_max'] = (max(arom) if arom else None)
    out['val_aromatic_flat_viol'] = int(sum(1 for v in arom if v > FLAT_THRESHOLD))
    dbl = [plane_max_deviation(xyz[g]) for g in info['double_groups']]
    out['val_n_double_bonds'] = len(dbl)
    out['val_double_bond_flat_max'] = (max(dbl) if dbl else None)
    # 입체 — 06 매핑은 대칭 원자 중 하나를 임의로 고르므로, 자기동형 전부에 대해 세고
    # 최소를 씁니다(대칭 재명명으로 없앨 수 있는 불일치는 진짜가 아닙니다).
    mol3d = with_conformer(info['mol'], xyz)
    # 본실행(292626)에서 1 pose 가 RDKit 입체 인식에서 "Invariant Violation(bad direction)"
    # 으로 죽어 나머지 feature 까지 잃었다. 입체만 null 로 두고 나머지는 살립니다.
    try:
        raw = stereo_mismatch(info, xyz)
        best = raw
        if raw > 0 and len(info['perms']) > 1:
            for p in info['perms'][1:]:
                # 순열 p: 템플릿 원자 q 가 관찰 원자 p[q] 의 자리 -> 좌표를 재배열
                cand = stereo_mismatch(info, xyz[np.asarray(p)])
                if cand < best:
                    best = cand
                    if best == 0:
                        break
        raw, best = int(raw), int(best)
    except Exception:
        raw, best = None, None
    out['val_n_chiral_centers'] = len(info['chiral']) + len(info['ez'])
    out['val_stereo_mismatch_raw'] = raw
    out['val_stereo_mismatch'] = best
    # 단백질 겹침
    if rec_xyz is not None and len(rec_xyz):
        dd = np.sqrt(((xyz[:, None, :] - rec_xyz[None, :, :]) ** 2).sum(axis=2))
        thr = CLASH_SCALE * (info['radii'][:, None] + rec_radii[None, :])
        out['val_vdw_overlap_frac'] = float((dd < thr).any(axis=1).mean())
    else:
        out['val_vdw_overlap_frac'] = None
    # 에너지
    e_pose, e_tors, e_rel, ok = energies(mol3d, do_energy)
    out['val_energy_pose'] = e_pose
    out['val_energy_relaxed'] = e_rel
    out['val_mmff_ok'] = ok
    out['val_torsion_energy'] = e_tors
    out['val_strain_energy'] = ((e_pose - e_rel) if (e_pose is not None and e_rel is not None) else None)
    return out


def receptor_heavy(atoms, chains):
    """수용체 체인의 중원자 좌표·반경."""
    import numpy as np
    xyz, rad = [], []
    cs = set(chains)
    for r in atoms:
        if str(r.get('label_asym_id')) not in cs or not c41.is_heavy(r):
            continue
        xyz.append(c41.xyz_of(r))
        rad.append(sf.VDW_RADII.get(str(r.get('type_symbol') or '').upper(), DEFAULT_RADIUS))
    return np.asarray(xyz, dtype=np.float64), np.asarray(rad, dtype=np.float64)


# ── 시스템 처리 ─────────────────────────────────────────────────────────────
def blank_row(p, status, reason=None):
    row = {k: p[k] for k in KEYS}
    row.update({'pose_id': c41.pose_id_of(p), 'schema_version': VERSION,
                'status': status, 'skip_reasons_json': audit.encoded([reason] if reason else []),
                'error_message': None})
    row.update(dict.fromkeys(FEATURES + DIAGNOSTICS))
    return row


def process_system(system, poses, entities, ligand_entity, max_bytes, timing, do_energy):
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
        info = template_info(smiles)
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
                coords = c41.ligand_coords_by_name(atoms, chain, comp, name_to_t, info['n'])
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
                if len(mapping_entry['atom_mapping']) != info['n']:
                    r.update(status='skipped', skip_reasons_json=audit.encoded(['mapping_partial']))
                    continue
                chain, comp, name_to_t = c41.ligand_template_from_mapping(atoms, mapping_entry)
                rchains = c41.receptor_chains_from_rows(atoms, rec_rows)
                if gen not in cache:
                    cache[gen] = (chain, comp, name_to_t, rchains)
                coords = c41.ligand_coords_from_mapping(atoms, mapping_entry, info['n'])
            rec_xyz, rec_rad = receptor_heavy(atoms, rchains)
            t2 = time.perf_counter()
            vals = validity_of(info, coords, rec_xyz, rec_rad, do_energy)
            timing['compute_s'] += time.perf_counter() - t2
            r.update(vals)
            r['val_mapping_reused'] = bool(reused)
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
    print(f'SHARD {args.shard_index}/{args.num_shards}: 시스템 {len(my_systems)}개 '
          f'| 에너지 {"계산" if not args.no_energy else "생략"}', flush=True)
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
                                  max_bytes, timing, not args.no_energy)
        rows.extend(sys_rows)
        for r in sys_rows:
            status_counter[r['status']] += 1
        if n_done % 5 == 0 or n_done == len(my_systems):
            el = time.perf_counter() - started
            print(f'SHARD {args.shard_index}: 시스템 {n_done}/{len(my_systems)} ({el:.0f}s, '
                  f'읽기+전체 {timing["read_s"]:.0f}s, 매핑 {timing["map_pose_n"]}회 '
                  f'{timing["map_pose_s"]:.0f}s, 검사·에너지 {timing["compute_s"]:.0f}s)', flush=True)
    c41.write_parquet(shard_path, pd.DataFrame(rows))
    helper.write_json(done_marker, {
        'shard_index': args.shard_index, 'num_shards': args.num_shards,
        'systems': len(my_systems), 'poses': len(rows), 'status_counts': dict(status_counter),
        'timing': dict(timing), 'energy': not args.no_energy,
        'elapsed_seconds': time.perf_counter() - started})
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
    c41.write_parquet(out / 'validity_features.parquet', merged)
    idx_total = 0
    for batch in pq.ParquetFile(args.index_run / 'pose_index.parquet').iter_batches(
            batch_size=50000, columns=['status'], use_threads=False):
        idx_total += sum(1 for s in batch.column('status').to_pylist() if s == 'ok')
    status_counter = Counter(merged['status'])
    computed = merged[merged['status'] == 'computed']
    variance, nulls = {}, {}
    if len(computed):
        g = computed.groupby('system_id')
        for f in FEATURES:
            nun = g[f].nunique(dropna=True)
            variance[f] = {'constant_share': round(float((nun <= 1).mean()), 4)}
            nulls[f] = round(float(computed[f].isna().mean()), 4)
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
        'mmff_ok_share': (round(float(computed['val_mmff_ok'].astype(float).mean()), 4)
                          if len(computed) and computed['val_mmff_ok'].notna().any() else None),
        'null_share': nulls,
        'within_system_variance': variance,
        'within_system_variance_worst_constant_share': round(float(worst), 4),
        'summary': {f: {'mean': (round(float(computed[f].mean()), 4) if computed[f].notna().any() else None),
                        'median': (round(float(computed[f].median()), 4) if computed[f].notna().any() else None)}
                    for f in FEATURES} if len(computed) else {},
        'elapsed_seconds': time.perf_counter() - started}
    helper.write_json(out / 'merge_report.json', report)
    ok = report['completeness_ok'] or args.allow_partial
    helper.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': 'VALIDITY_COMPLETE' if ok else 'INCOMPLETE',
        'output_dir': str(out), 'poses': int(len(merged)), 'index_ok_poses': idx_total,
        'computed': status_counter.get('computed', 0),
        'worst_constant_share': round(float(worst), 4)})
    print('MERGE:', 'OK' if ok else 'INCOMPLETE', '| poses', len(merged), '/', idx_total,
          '| computed', status_counter.get('computed', 0),
          '| skipped', status_counter.get('skipped', 0),
          '| errors', status_counter.get('error', 0), flush=True)
    print('MMFF 가능 비율:', report['mmff_ok_share'], flush=True)
    print('feature 별 null 비율 / 시스템 내 상수 비율:', flush=True)
    for f in FEATURES:
        if f in variance:
            print(f"  {f:28s} null {nulls[f]:.4f}  상수 {variance[f]['constant_share']:.4f}", flush=True)
    print('skip 사유:', dict(skip_reasons.most_common(8)), flush=True)
    if errs:
        print('오류 메시지:', dict(errs.most_common(5)), flush=True)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description='물리적 타당성 feature 추출(샤드) / 병합')
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--num-shards', type=int, default=200)
    parser.add_argument('--shard-index', type=int, default=None)
    parser.add_argument('--index-run', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--roles-run', type=Path, default=DEFAULT_ROLES)
    parser.add_argument('--max-systems', type=int, default=None)
    parser.add_argument('--max-cif-mib', type=int, default=128)
    parser.add_argument('--no-energy', action='store_true',
                        help='MMFF 에너지 둘(비틀림·변형)을 생략합니다. 비용 확인용.')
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
