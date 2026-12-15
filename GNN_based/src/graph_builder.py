#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""예측 구조(.cif) 하나에서 결합 포켓 그래프와 원자 피처를 뽑습니다.

gemmi 로 구조를 읽고, `ligands/<CCD>.smi` 템플릿과 RDKit 로 리간드의 결합 차수를
복원한 뒤, 리간드 반경 `pocket_cutoff`(기본 6.0Å) 안의 단백질 원자만 남깁니다.

[GT 금지 규칙] 여기서 나오는 값은 전부 **예측 구조 파일 하나만으로** 계산됩니다.
정답 구조도, `sc_rmsd` 도 읽지 않습니다. 블라인드 타겟에서 그대로 돌아가야 합니다.

**엣지는 저장하지 않습니다.** 원자 좌표와 피처만 캐시하고, 엣지는 학습 때
`inter_edge_cutoff`·`intra_edge_cutoff` 로 그때그때 만듭니다. 그래야 엣지 기준을
바꿀 때 46만 포즈를 다시 전처리하지 않아도 되고, 캐시도 10배 작아집니다.

주의: `.cif` 의 B-factor 칸에는 예측 모델이 쓴 per-atom pLDDT 가 들어 있습니다.
생성 모델이 스스로 낸 신뢰도이므로 GT 가 아니고, 피처로 써도 됩니다.
"""
import sys

sys.dont_write_bytecode = True

import re

import numpy as np

# ────────────────────────────────────────────────────────────────────────────
# 원자 피처 사전
# ────────────────────────────────────────────────────────────────────────────

ELEMENTS = ('C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I', 'Se', 'B')
METALS = frozenset(('Mg', 'Mn', 'Zn', 'Fe', 'Ca', 'Na', 'K', 'Cu', 'Co', 'Ni',
                    'Cd', 'Hg', 'Pt', 'Mo', 'W', 'V', 'Cr', 'Al', 'Li', 'Sr', 'Ba'))
HYBRIDIZATIONS = ('SP', 'SP2', 'SP3', 'SP3D', 'SP3D2')

AMINO_ACIDS = ('ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
               'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL')
BACKBONE_ATOMS = frozenset(('N', 'CA', 'C', 'O', 'OXT'))

# 단백질 원자의 방향족·수소결합 성질. RDKit 을 단백질 전체에 돌리면 46만 포즈에서
# 감당이 안 되므로 표준 잔기의 표를 씁니다(좌표와 무관하게 결정되는 성질입니다).
AROMATIC_RING_ATOMS = {
    'PHE': {'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'},
    'TYR': {'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'},
    'TRP': {'CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'},
    'HIS': {'CG', 'ND1', 'CD2', 'CE1', 'NE2'},
}
# 수소 주개(결합한 H 를 가진 N/O/S).
PROTEIN_DONORS = {
    'ARG': {'NE', 'NH1', 'NH2'}, 'ASN': {'ND2'}, 'GLN': {'NE2'},
    'HIS': {'ND1', 'NE2'}, 'LYS': {'NZ'}, 'SER': {'OG'}, 'THR': {'OG1'},
    'TRP': {'NE1'}, 'TYR': {'OH'}, 'CYS': {'SG'},
}
# 수소 받개(고립 전자쌍을 가진 O/N/S).
PROTEIN_ACCEPTORS = {
    'ASP': {'OD1', 'OD2'}, 'GLU': {'OE1', 'OE2'}, 'ASN': {'OD1'}, 'GLN': {'OE1'},
    'HIS': {'ND1', 'NE2'}, 'SER': {'OG'}, 'THR': {'OG1'}, 'TYR': {'OH'},
    'MET': {'SD'}, 'CYS': {'SG'},
}
# sp2 로 보는 곁사슬 원자(평면 작용기). 그 외 탄소는 sp3 로 둡니다.
PROTEIN_SP2 = {
    'ARG': {'CZ', 'NE', 'NH1', 'NH2'}, 'ASN': {'CG', 'OD1', 'ND2'},
    'ASP': {'CG', 'OD1', 'OD2'}, 'GLN': {'CD', 'OE1', 'NE2'},
    'GLU': {'CD', 'OE1', 'OE2'},
}

# 피처 벡터 구성. 순서가 곧 열 의미이므로 바꾸면 캐시를 다시 만들어야 합니다.
FEATURE_NAMES = (
    tuple(f'elem_{e}' for e in ELEMENTS) + ('elem_metal', 'elem_other')
    + ('is_ligand', 'is_aromatic', 'is_hbond_donor', 'is_hbond_acceptor', 'in_ring')
    + tuple(f'hyb_{h}' for h in HYBRIDIZATIONS) + ('hyb_other',)
    + ('formal_charge', 'heavy_degree')
    + tuple(f'res_{r}' for r in AMINO_ACIDS) + ('res_other',)
    + ('is_backbone', 'plddt')
)
NUM_FEATURES = len(FEATURE_NAMES)
PLDDT_INDEX = FEATURE_NAMES.index('plddt')

_ELEM_INDEX = {e: i for i, e in enumerate(ELEMENTS)}
_METAL_INDEX = len(ELEMENTS)
_OTHER_ELEM_INDEX = len(ELEMENTS) + 1
_FLAG_BASE = len(ELEMENTS) + 2            # is_ligand ...
_HYB_BASE = _FLAG_BASE + 5
_CHARGE_INDEX = _HYB_BASE + len(HYBRIDIZATIONS) + 1
_DEGREE_INDEX = _CHARGE_INDEX + 1
_RES_BASE = _DEGREE_INDEX + 1
_RES_OTHER_INDEX = _RES_BASE + len(AMINO_ACIDS)
_BACKBONE_INDEX = _RES_OTHER_INDEX + 1
_AA_INDEX = {r: i for i, r in enumerate(AMINO_ACIDS)}


# ────────────────────────────────────────────────────────────────────────────
# 구조 읽기
# ────────────────────────────────────────────────────────────────────────────

WATER_NAMES = frozenset(('HOH', 'WAT', 'DOD', 'H2O'))
# 생성 모델마다 리간드 잔기 이름이 다릅니다. 실제 파일에서 확인한 규칙:
#   af3 → LIG_B (LIG_<체인>)   bt2 → LIG1   of3 → LIG0   pt2 → L01
# CCD 코드(예: NAG)를 쓰는 배치도 있어 그것도 받습니다.
LIGAND_NAME_PATTERN = re.compile(r'^(?:LIG|UNL|UNK|MOL|DRG)[0-9A-Z_]*$|^L[0-9]+$')


def _classify_residues(model, ligand_ccd, template_atoms=None):
    """어느 잔기가 리간드인지 고릅니다. (리간드 잔기 집합, 판정 근거)

    우선순위를 셋 둡니다. 뒤로 갈수록 근거가 약하므로 근거를 함께 돌려줍니다.

      1) `name`      이름이 리간드 규칙에 맞거나 CCD 코드와 같은 잔기.
                     템플릿 원자 수를 알면 **합계가 그 배수인지까지 확인**합니다.
      2) `atom_count` 이름으로 못 찾았을 때, 중원자 수가 템플릿과 **정확히 같은** 잔기.
                     이름 규칙이 또 바뀌어도 분자 크기로 찾아냅니다.
      3) `non_polymer` 마지막 수단 — 아미노산·핵산·물이 아닌 잔기 전부.

    3번만 쓰면 금속 이온이나 보조인자까지 리간드로 끌려옵니다. 실제로 pt2 가 쓰는
    `L01` 이 1번 규칙에서 빠져 3번으로 내려간 적이 있어(파일럿에서 포즈의 25%),
    이름에 기대지 않는 2번을 사이에 두었습니다.
    """
    import gemmi

    ccd = (ligand_ccd or '').upper()
    named, sized, others = [], [], []
    for chain in model:
        for residue in chain:
            name = residue.name.upper()
            if name in WATER_NAMES:
                continue
            heavy = sum(1 for a in residue if a.element.name != 'H')
            key = (chain.name, residue.seqid.num, name, heavy)
            if LIGAND_NAME_PATTERN.match(name) or (ccd and name == ccd):
                named.append(key)
                continue
            info = gemmi.find_tabulated_residue(residue.name)
            if info is not None and (info.is_amino_acid() or info.is_nucleic_acid()):
                continue
            if template_atoms and heavy == template_atoms:
                sized.append(key)
            others.append(key)

    def strip(entries):
        return {(c, s, n) for c, s, n, _ in entries}

    if named:
        total = sum(h for *_, h in named)
        if not template_atoms or (total and total % template_atoms == 0):
            return strip(named), 'name'
        # 이름은 맞는데 크기가 안 맞습니다. 크기로 다시 찾아봅니다.
    if sized:
        return strip(sized), 'atom_count'
    if named:
        return strip(named), 'name_size_mismatch'
    return strip(others), 'non_polymer'


def read_pose(cif_path, ligand_ccd=None, template_atoms=None):
    """.cif 하나를 읽어 단백질 원자와 리간드 원자를 갈라 돌려줍니다.

    돌려주는 값: (단백질 원자, 리간드 원자, 정보)
    """
    import gemmi

    structure = gemmi.read_structure(str(cif_path))
    structure.setup_entities()
    if len(structure) == 0:
        raise ValueError('모델이 없는 구조 파일입니다.')
    model = structure[0]

    ligand_keys, rule = _classify_residues(model, ligand_ccd, template_atoms)
    protein, ligand = [], []
    ligand_names = []
    for chain in model:
        for residue in chain:
            name = residue.name.upper()
            if name in WATER_NAMES:
                continue
            key = (chain.name, residue.seqid.num, name)
            is_ligand = key in ligand_keys
            if is_ligand:
                ligand_names.append(f'{chain.name}/{name}')
            target = ligand if is_ligand else protein
            for atom in residue:
                if atom.element.name == 'H':
                    continue                      # 수소는 쓰지 않습니다(예측 구조에 없거나 불완전).
                target.append({
                    'element': atom.element.name,
                    'name': atom.name.strip().upper(),
                    'residue': name,
                    'chain': chain.name,
                    'seq': residue.seqid.num,
                    'xyz': (atom.pos.x, atom.pos.y, atom.pos.z),
                    # AF3 계열은 B-factor 칸에 per-atom pLDDT 를 씁니다(0~100).
                    'plddt': float(atom.b_iso),
                })
    info = {'n_residues': len(ligand_names), 'names': ligand_names, 'rule': rule}
    return protein, ligand, info


def read_smiles(smi_path):
    """`ligands/<CCD>.smi` 에서 SMILES 문자열만 읽습니다."""
    from pathlib import Path
    text = Path(smi_path).read_text(encoding='utf-8', errors='replace').strip()
    if not text:
        raise ValueError('빈 .smi 파일입니다.')
    return text.splitlines()[0].split()[0]


# ────────────────────────────────────────────────────────────────────────────
# 리간드 — 템플릿으로 결합 차수 복원
# ────────────────────────────────────────────────────────────────────────────

def ligand_mol_from_atoms(atoms):
    """좌표만 있는 리간드 원자 목록으로 RDKit 분자를 만듭니다(결합은 거리로 추정)."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D

    editable = Chem.RWMol()
    conformer = Chem.Conformer(len(atoms))
    for index, atom in enumerate(atoms):
        symbol = atom['element'].capitalize()
        editable.AddAtom(Chem.Atom(symbol))
        x, y, z = atom['xyz']
        conformer.SetAtomPosition(index, Point3D(float(x), float(y), float(z)))
    mol = editable.GetMol()
    mol.AddConformer(conformer)
    rdDetermineBonds.DetermineConnectivity(mol)
    return mol


# 공유결합 반지름(Å). 기대 결합 길이로 대칭 모호성을 푸는 데만 씁니다.
COVALENT_RADII = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57, 'P': 1.07,
                  'S': 1.05, 'Cl': 1.02, 'Br': 1.20, 'I': 1.39, 'Se': 1.20, 'B': 0.84}
_DEFAULT_RADIUS = 1.40
# 결합 차수가 올라가면 짧아지는 정도.
_ORDER_SHRINK = {'SINGLE': 0.00, 'AROMATIC': 0.06, 'DOUBLE': 0.13, 'TRIPLE': 0.22}
MAX_SYMMETRY_MATCHES = 256


def _expected_bond_length(template, bond):
    """템플릿 결합 하나의 기대 길이."""
    a = template.GetAtomWithIdx(bond.GetBeginAtomIdx()).GetSymbol()
    b = template.GetAtomWithIdx(bond.GetEndAtomIdx()).GetSymbol()
    base = (COVALENT_RADII.get(a, _DEFAULT_RADIUS) + COVALENT_RADII.get(b, _DEFAULT_RADIUS))
    return base - _ORDER_SHRINK.get(str(bond.GetBondType()), 0.0)


def _best_symmetry_match(mol, template, query):
    """대칭 때문에 매핑이 여러 개면 **실제 결합 길이에 가장 잘 맞는 것**을 고릅니다.

    인산기(`P(=O)(O)O`)처럼 대칭인 작용기는 연결 관계만으로는 `P=O` 와 `P-OH` 를
    구분할 수 없습니다. 그런데 둘은 길이가 다릅니다(P=O 약 1.48Å, P-OH 약 1.60Å).
    구조 파일의 좌표가 그 차이를 알고 있으므로, 기대 길이와의 오차가 가장 작은
    매핑을 씁니다. 이걸 안 하면 수소결합 주개가 엉뚱한 산소에 붙습니다.
    """
    matches = mol.GetSubstructMatches(query, uniquify=False,
                                      maxMatches=MAX_SYMMETRY_MATCHES)
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    positions = mol.GetConformer().GetPositions()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), _expected_bond_length(template, b))
             for b in template.GetBonds()]
    best, best_score = None, float('inf')
    for match in matches:
        score = 0.0
        for i, j, expected in bonds:
            delta = positions[match[i]] - positions[match[j]]
            score += (float(np.sqrt(delta @ delta)) - expected) ** 2
        if score < best_score:
            best, best_score = match, score
    return best


def _flatten_for_matching(mol):
    """결합 차수·방향족성을 지운 사본. 연결 관계만으로 매칭하기 위한 질의용입니다."""
    from rdkit import Chem
    flat = Chem.RWMol(mol)
    for bond in flat.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    for atom in flat.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetFormalCharge(0)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
    flat = flat.GetMol()
    flat.UpdatePropertyCache(strict=False)
    return flat


def template_properties(template):
    """SMILES 템플릿의 원자별 화학 성질. 템플릿은 수소 개수까지 정확합니다."""
    donors, acceptors = set(), set()
    try:
        for feature in _feature_factory().GetFeaturesForMol(template):
            family = feature.GetFamily()
            if family == 'Donor':
                donors.update(feature.GetAtomIds())
            elif family == 'Acceptor':
                acceptors.update(feature.GetAtomIds())
    except Exception:
        for atom in template.GetAtoms():
            if atom.GetSymbol() in ('N', 'O') and atom.GetTotalNumHs() > 0:
                donors.add(atom.GetIdx())
            if atom.GetSymbol() in ('N', 'O', 'F'):
                acceptors.add(atom.GetIdx())
    return [{
        'aromatic': bool(a.GetIsAromatic()),
        'donor': a.GetIdx() in donors,
        'acceptor': a.GetIdx() in acceptors,
        'in_ring': bool(a.IsInRing()),
        'hybridization': str(a.GetHybridization()),
        'formal_charge': int(a.GetFormalCharge()),
        'degree': int(a.GetDegree()),
    } for a in template.GetAtoms()]


def ligand_properties(atoms, smiles):
    """리간드 원자별 화학 성질과 **표준 원자 순서**를 돌려줍니다.

    돌려주는 값: (성질 목록, 상태, 순서)
      성질 — 돌려준 `순서`대로 정렬된 원자별 성질
      순서 — 입력 `atoms` 의 인덱스 목록. 이 순서로 재배열하면 템플릿 원자 순서가 됩니다.

    **성질은 SMILES 템플릿에서 읽습니다.** 좌표에서 만든 분자로는 방향족 고리의
    암시적 수소가 복원되지 않아 하이드록실·아민이 수소결합 주개로 인식되지
    않습니다(실제로 관찰된 오류). 템플릿은 수소 개수·방향족성·혼성이 정확합니다.

    **원자 순서를 템플릿 기준으로 맞추는 것이 중요합니다.** af3·bt2·of3·pt2 가 같은
    리간드를 서로 다른 원자 순서로 쓸 수 있는데, 순서가 다르면 포즈 간 RMSD 가
    엉뚱하게 커집니다(명세서의 "4개 모델 간 원자 인덱스 정렬").

    상태:
      'template'      — 템플릿 한 벌 매칭 성공. 성질과 순서 모두 정확합니다.
      'template_multi'— 리간드가 여러 벌. 벌마다 매칭해 이어 붙였습니다.
      'element_only'  — 매칭 실패. 원소만 보고 추정하며 **순서를 맞추지 못했습니다.**
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    n = len(atoms)
    identity = list(range(n))
    fallback = [{'aromatic': False,
                 'donor': atoms[i]['element'].capitalize() in ('N', 'O'),
                 'acceptor': atoms[i]['element'].capitalize() in ('N', 'O', 'F'),
                 'in_ring': False, 'hybridization': None,
                 'formal_charge': 0, 'degree': 0} for i in range(n)]
    if not smiles:
        return fallback, 'element_only', identity
    try:
        template = Chem.MolFromSmiles(smiles)
        if template is None:
            return fallback, 'element_only', identity
        size = template.GetNumAtoms()
        if size == 0 or n % size != 0:
            return fallback, 'element_only', identity
        copies = n // size

        mol = ligand_mol_from_atoms(atoms)
        query = _flatten_for_matching(template)
        source = template_properties(template)

        if copies == 1:
            match = _best_symmetry_match(mol, template, query)
            if not match or len(match) != n:
                return fallback, 'element_only', identity
            return list(source), 'template', list(match)

        # 리간드가 여러 벌이면 연결 요소(벌)마다 따로 맞춥니다. 벌끼리의 순서는
        # 임의여도 됩니다 — 똑같은 분자라 포즈 간 RMSD 의 대칭 보정이 흡수합니다.
        order, props = [], []
        for fragment in Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False):
            if len(fragment) != size:
                return fallback, 'element_only', identity
            sub = Chem.RWMol()
            conformer = Chem.Conformer(size)
            positions = mol.GetConformer().GetPositions()
            local = {}
            for local_index, global_index in enumerate(fragment):
                local[local_index] = global_index
                sub.AddAtom(Chem.Atom(mol.GetAtomWithIdx(global_index).GetSymbol()))
                x, y, z = positions[global_index]
                from rdkit.Geometry import Point3D
                conformer.SetAtomPosition(local_index, Point3D(float(x), float(y), float(z)))
            reverse = {g: l for l, g in local.items()}
            for bond in mol.GetBonds():
                a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                if a in reverse and b in reverse:
                    sub.AddBond(reverse[a], reverse[b], Chem.BondType.SINGLE)
            sub = sub.GetMol()
            sub.AddConformer(conformer)
            sub.UpdatePropertyCache(strict=False)
            match = _best_symmetry_match(sub, template, query)
            if not match or len(match) != size:
                return fallback, 'element_only', identity
            order.extend(local[i] for i in match)
            props.extend(source)
        if len(order) != n:
            return fallback, 'element_only', identity
        return props, 'template_multi', order
    except Exception:
        return fallback, 'element_only', identity


_FACTORY = None


def _feature_factory():
    """RDKit 의 기본 약리단 정의(수소결합 주개·받개)를 한 번만 만듭니다."""
    global _FACTORY
    if _FACTORY is None:
        import os
        from rdkit import RDConfig
        from rdkit.Chem import ChemicalFeatures
        _FACTORY = ChemicalFeatures.BuildFeatureFactory(
            os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef'))
    return _FACTORY


# ────────────────────────────────────────────────────────────────────────────
# 포켓 추출과 피처 조립
# ────────────────────────────────────────────────────────────────────────────

def template_heavy_atoms(smiles):
    """SMILES 템플릿의 중원자 수. 리간드 잔기를 크기로 확인하는 데 씁니다."""
    if not smiles:
        return None
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumAtoms() if mol is not None else None


def pocket_indices(protein_xyz, ligand_xyz, cutoff):
    """리간드 원자에서 cutoff 안에 있는 단백질 원자의 인덱스."""
    from scipy.spatial import cKDTree
    if len(protein_xyz) == 0 or len(ligand_xyz) == 0:
        return np.empty(0, dtype=np.int64)
    tree = cKDTree(protein_xyz)
    hits = tree.query_ball_point(ligand_xyz, r=float(cutoff))
    keep = set()
    for group in hits:
        keep.update(group)
    return np.array(sorted(keep), dtype=np.int64)


def _element_slot(symbol):
    """원소 one-hot 자리를 고릅니다."""
    symbol = (symbol or '').capitalize()
    if symbol in _ELEM_INDEX:
        return _ELEM_INDEX[symbol]
    if symbol in METALS:
        return _METAL_INDEX
    return _OTHER_ELEM_INDEX


def _protein_row(atom):
    """단백질 원자 하나의 피처 행."""
    row = np.zeros(NUM_FEATURES, dtype=np.float32)
    row[_element_slot(atom['element'])] = 1.0
    residue, name, element = atom['residue'], atom['name'], atom['element'].capitalize()

    aromatic = name in AROMATIC_RING_ATOMS.get(residue, ())
    donor = (name == 'N') or (name in PROTEIN_DONORS.get(residue, ()))
    acceptor = (name == 'O') or (name == 'OXT') or (name in PROTEIN_ACCEPTORS.get(residue, ()))
    row[_FLAG_BASE + 1] = float(aromatic)
    row[_FLAG_BASE + 2] = float(donor)
    row[_FLAG_BASE + 3] = float(acceptor)
    row[_FLAG_BASE + 4] = float(aromatic)          # 고리 안 = 방향족 고리뿐(PRO 는 아래에서)
    if residue == 'PRO' and name in ('CB', 'CG', 'CD', 'CA', 'N'):
        row[_FLAG_BASE + 4] = 1.0

    if aromatic:
        hybridization = 'SP2'
    elif name == 'C' or name == 'O' or name in PROTEIN_SP2.get(residue, ()):
        hybridization = 'SP2'                      # 백본 카보닐과 평면 곁사슬
    elif element in ('C', 'N', 'O', 'S'):
        hybridization = 'SP3'
    else:
        hybridization = None
    if hybridization in HYBRIDIZATIONS:
        row[_HYB_BASE + HYBRIDIZATIONS.index(hybridization)] = 1.0
    else:
        row[_HYB_BASE + len(HYBRIDIZATIONS)] = 1.0

    if residue in _AA_INDEX:
        row[_RES_BASE + _AA_INDEX[residue]] = 1.0
    else:
        row[_RES_OTHER_INDEX] = 1.0
    row[_BACKBONE_INDEX] = float(name in BACKBONE_ATOMS)
    row[PLDDT_INDEX] = atom['plddt'] / 100.0
    return row


def _ligand_row(atom, prop):
    """리간드 원자 하나의 피처 행."""
    row = np.zeros(NUM_FEATURES, dtype=np.float32)
    row[_element_slot(atom['element'])] = 1.0
    row[_FLAG_BASE + 0] = 1.0                      # is_ligand
    row[_FLAG_BASE + 1] = float(prop['aromatic'])
    row[_FLAG_BASE + 2] = float(prop['donor'])
    row[_FLAG_BASE + 3] = float(prop['acceptor'])
    row[_FLAG_BASE + 4] = float(prop['in_ring'])
    hybridization = (prop.get('hybridization') or '').upper()
    if hybridization in HYBRIDIZATIONS:
        row[_HYB_BASE + HYBRIDIZATIONS.index(hybridization)] = 1.0
    else:
        row[_HYB_BASE + len(HYBRIDIZATIONS)] = 1.0
    row[_CHARGE_INDEX] = float(np.clip(prop.get('formal_charge', 0), -2, 2))
    row[_DEGREE_INDEX] = float(min(prop.get('degree', 0), 6)) / 6.0
    row[_RES_OTHER_INDEX] = 1.0                    # 리간드는 잔기 one-hot 을 쓰지 않습니다
    row[PLDDT_INDEX] = atom['plddt'] / 100.0
    return row


def build_pose_graph(cif_path, ligand_ccd, smiles, pocket_cutoff=6.0,
                     max_pocket_atoms=None):
    """포즈 하나의 그래프 재료(노드 피처·좌표·리간드 마스크)를 만듭니다.

    엣지는 만들지 않습니다 — 학습 때 좌표에서 반경 그래프로 만듭니다.
    """
    template_atoms = template_heavy_atoms(smiles)
    protein, ligand, ligand_info = read_pose(cif_path, ligand_ccd, template_atoms)
    if not ligand:
        raise ValueError(f'리간드 원자를 찾지 못했습니다 (ccd={ligand_ccd}). '
                         f'판정 규칙={ligand_info["rule"]}')
    if not protein:
        raise ValueError('단백질 원자를 찾지 못했습니다.')

    ligand_xyz = np.array([a['xyz'] for a in ligand], dtype=np.float32)
    protein_xyz = np.array([a['xyz'] for a in protein], dtype=np.float32)
    keep = pocket_indices(protein_xyz, ligand_xyz, pocket_cutoff)
    if keep.size == 0:
        raise ValueError(f'포켓이 비었습니다 (반경 {pocket_cutoff}Å 안에 단백질 원자 없음).')
    if max_pocket_atoms is not None and keep.size > max_pocket_atoms:
        # 리간드 중심에서 가까운 순으로 자릅니다(아주 큰 계면에서 메모리 폭주 방지).
        center = ligand_xyz.mean(axis=0)
        order = np.argsort(np.linalg.norm(protein_xyz[keep] - center, axis=1))
        keep = keep[np.sort(order[:max_pocket_atoms])]

    props, ligand_status, order = ligand_properties(ligand, smiles)
    # 템플릿 순서로 재배열합니다. 모델이 달라도 같은 자리의 원자가 같은 인덱스가 됩니다.
    ligand = [ligand[i] for i in order]
    ligand_xyz = ligand_xyz[np.asarray(order, dtype=np.int64)]

    rows = [_ligand_row(atom, prop) for atom, prop in zip(ligand, props)]
    rows += [_protein_row(protein[i]) for i in keep]

    x = np.asarray(rows, dtype=np.float32)
    pos = np.concatenate([ligand_xyz, protein_xyz[keep]], axis=0).astype(np.float32)
    is_ligand = np.zeros(len(rows), dtype=bool)
    is_ligand[:len(ligand)] = True
    return {
        'x': x, 'pos': pos, 'is_ligand': is_ligand,
        'n_ligand_atoms': len(ligand), 'n_pocket_atoms': int(keep.size),
        'n_ligand_residues': ligand_info['n_residues'],
        'ligand_residue_names': ';'.join(sorted(set(ligand_info['names'])))[:60],
        'ligand_rule': ligand_info['rule'],
        'ligand_status': ligand_status,
        'ligand_elements': [a['element'] for a in ligand],
        'ligand_xyz': ligand_xyz,          # consensus 계산에 쓰고 캐시에는 넣지 않습니다
        'mean_plddt': float(np.mean([a['plddt'] for a in ligand])),
        'mean_pocket_plddt': float(np.mean([protein[i]['plddt'] for i in keep])),
    }
