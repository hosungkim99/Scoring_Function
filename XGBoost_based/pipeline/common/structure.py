#!/usr/bin/env python3
"""CIF 읽기와 원자 행·좌표 — 공통 모듈.

CIF 를 좌표·식별자를 바꾸지 않고 읽어 범주 행과 원자 표를 돌려주는 것,
그리고 행 번호로 중원자 좌표와 잔기 키를 뽑는 것. 04·07 에 흩어져 있었고
read_atoms 는 11개 파일, pick_coords 는 9개 파일이 씁니다.

이 파일의 함수와 상수는 원래 파이프라인 스크립트 안에 있던 것을 **소스 줄 그대로**
옮긴 것입니다. 한 글자도 다시 쓰지 않았습니다. 원래 자리에는 같은 이름의 호환
별칭이 남아 있어 부르는 쪽 코드는 바뀌지 않았습니다.

옮겨온 곳:
    RESIDUE_FIELDS         <- 04_audit_selected_structures.py
    WATER_NAMES            <- 04_audit_selected_structures.py
    MAX_ATOMS              <- 07_contact_features.py
    clean                  <- 04_audit_selected_structures.py
    rows                   <- 04_audit_selected_structures.py
    entity_kind            <- 04_audit_selected_structures.py
    finite_number          <- 04_audit_selected_structures.py
    inspect_cif            <- 04_audit_selected_structures.py
    load_atom_sets         <- 07_contact_features.py
    read_atoms             <- 07_contact_features.py
    pick_coords            <- 07_contact_features.py

common 은 파이프라인 스크립트를 부르지 않습니다(순환 방지).
"""
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import types
import gemmi
import numpy as np

# common/io.py 는 같은 폴더의 형제입니다. 옮겨온 본문이 쓰는 이름을 맞춰 둡니다.
# paths.load_common 과 같은 이름으로 sys.modules 에 등록해, 한 프로세스에 io 가 한 벌만
# 되게 합니다(사슬 어디서 불러도 같은 함수 객체입니다).
_io_key = 'scoring_common_io'
if _io_key in sys.modules:
    _io = sys.modules[_io_key]
else:
    _io_spec = importlib.util.spec_from_file_location(_io_key, Path(__file__).with_name('io.py'))
    _io = importlib.util.module_from_spec(_io_spec)
    sys.modules[_io_key] = _io
    _io_spec.loader.exec_module(_io)
encoded = _io.encoded
read_bytes = _io.read_bytes


RESIDUE_FIELDS = ('pdbx_PDB_model_num', 'label_asym_id', 'auth_asym_id', 'label_entity_id',
                  'label_seq_id', 'auth_seq_id', 'pdbx_PDB_ins_code', 'label_comp_id')

WATER_NAMES = {'HOH', 'DOD', 'WAT', 'H2O'}

MAX_ATOMS = 250000

def clean(value):
    """Gemmi가 해석한 두 종류의 CIF 결측값을 보고서에서 null로 정규화합니다."""
    return None if value is None or value is False else value


def rows(block, prefix, max_rows=None):
    """CIF 범주를 읽으며 열 길이와 행 수 상한을 확인합니다."""
    data = block.get_mmcif_category(prefix)
    if not data:
        return []
    sizes = {len(value) for value in data.values()}
    if len(sizes) != 1:
        raise ValueError(f'CIF 범주의 열 길이가 다릅니다: {prefix}')
    count = sizes.pop()
    if max_rows is not None and count > max_rows:
        raise ValueError(f'점검용 행 수 상한을 초과했습니다: {prefix}, {count}')
    return [{key: clean(value[i]) for key, value in data.items()} for i in range(count)]


def entity_kind(entity_type, polymer_type, comp_types):
    """메타데이터가 지시하는 화학적 유형만 분류하며 생물학적 역할은 확정하지 않습니다."""
    if entity_type == 'polymer':
        if polymer_type and polymer_type.lower().startswith('polypeptide'):
            return 'polypeptide_declared'
        if polymer_type:
            return 'other_polymer_declared'
        if comp_types and all('peptide linking' in value for value in comp_types):
            return 'peptide_like_inferred'
        return 'polymer_type_unknown'
    return {'non-polymer': 'non_polymer', 'water': 'water_declared',
            'branched': 'branched'}.get(entity_type, 'entity_type_unknown')


def finite_number(value):
    """유효한 유한 실수만 반환합니다."""
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def inspect_cif(path, max_bytes, max_atoms, expected_size=None, expected_mtime=None):
    """좌표와 식별자를 변경하지 않고 한 CIF의 구조적 구성을 요약합니다."""
    import gemmi
    with path.open('rb') as handle:
        before = os.fstat(handle.fileno())
        if expected_size is not None and before.st_size != expected_size:
            raise ValueError('목록 작성 이후 구조 파일 크기가 변경됐습니다.')
        if expected_mtime is not None and before.st_mtime_ns != expected_mtime:
            raise ValueError('목록 작성 이후 구조 파일 수정 시각이 변경됐습니다.')
        if before.st_size > max_bytes:
            raise ValueError('점검용 파일 크기 상한을 초과했습니다.')
        raw = handle.read(max_bytes + 1)
        after = os.fstat(handle.fileno())
    if len(raw) > max_bytes or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('읽는 동안 구조 파일이 변경됐거나 크기 상한을 초과했습니다.')
    block = gemmi.cif.read_string(raw.decode('utf-8')).sole_block()
    atoms = rows(block, '_atom_site.', max_atoms)
    if not atoms:
        raise ValueError('원자 좌표 표가 없습니다.')
    required = ('type_symbol', 'label_comp_id', 'label_atom_id', 'Cartn_x', 'Cartn_y', 'Cartn_z')
    if any(field not in atoms[0] for field in required):
        raise ValueError('좌표 분석에 필요한 원자 열이 없습니다.')
    categories = {name: rows(block, name) for name in (
        '_entity.', '_entity_poly.', '_struct_asym.', '_chem_comp.',
        '_chem_comp_atom.', '_chem_comp_bond.', '_struct_conn.')}
    entity_map = {r.get('id'): r for r in categories['_entity.']}
    polymer_map = {r.get('entity_id'): r for r in categories['_entity_poly.']}
    comp_map = {r.get('id'): r for r in categories['_chem_comp.']}
    asym_map = {r.get('id'): r.get('entity_id') for r in categories['_struct_asym.']}
    bond_counts = Counter(r.get('comp_id') for r in categories['_chem_comp_bond.'])
    comp_atom_counts = Counter(r.get('comp_id') for r in categories['_chem_comp_atom.'])
    element_cache = {}
    counters = Counter()
    groups = defaultdict(list)
    residue_groups = defaultdict(list)
    identities = Counter()
    for atom in atoms:
        symbol = str(atom.get('type_symbol') or '').upper()
        if symbol not in element_cache:
            element = gemmi.Element(symbol)
            element_cache[symbol] = (element.atomic_number, element.is_metal)
        atomic_number, metal = element_cache[symbol]
        atom['_heavy'] = atomic_number > 1
        atom['_metal'] = bool(metal)
        counters['unknown_element_atoms'] += atomic_number == 0
        counters['hydrogen_atoms'] += atomic_number == 1
        counters['heavy_atoms'] += atomic_number > 1
        counters['metal_atoms'] += bool(metal)
        counters['invalid_coordinate_atoms'] += any(finite_number(atom.get(k)) is None for k in ('Cartn_x', 'Cartn_y', 'Cartn_z'))
        occupancy = finite_number(atom.get('occupancy'))
        counters['missing_or_invalid_occupancy_atoms'] += occupancy is None
        counters['nonunit_occupancy_atoms'] += occupancy is not None and abs(occupancy - 1) > 1e-8
        counters['altloc_atoms'] += atom.get('label_alt_id') is not None
        counters['missing_model_id_atoms'] += atom.get('pdbx_PDB_model_num') is None
        counters['missing_chain_id_atoms'] += atom.get('label_asym_id') is None
        counters['missing_atom_name_atoms'] += atom.get('label_atom_id') is None
        counters['missing_comp_id_atoms'] += atom.get('label_comp_id') is None
        counters['unknown_entity_atoms'] += atom.get('label_entity_id') not in entity_map
        chain = atom.get('label_asym_id')
        counters['asym_entity_mismatch_atoms'] += chain in asym_map and asym_map[chain] != atom.get('label_entity_id')
        key = tuple(atom.get(k) for k in RESIDUE_FIELDS)
        identities[key + (atom.get('label_atom_id'), atom.get('label_alt_id'))] += 1
        residue_groups[key].append(atom)
        group = tuple(atom.get(k) for k in ('pdbx_PDB_model_num', 'label_asym_id', 'auth_asym_id', 'label_entity_id'))
        groups[group].append(atom)
    duplicate_rows = sum(count - 1 for count in identities.values() if count > 1)
    entity_records = []
    kinds = {}
    for key, group_atoms in groups.items():
        model, chain, auth_chain, entity_id = key
        entity = entity_map.get(entity_id, {})
        etype = str(entity.get('type') or '').lower()
        ptype = polymer_map.get(entity_id, {}).get('type')
        components = sorted({a.get('label_comp_id') for a in group_atoms if a.get('label_comp_id')})
        types = [str(comp_map.get(comp, {}).get('type') or '').lower() for comp in components]
        kind = entity_kind(etype, ptype, types)
        kinds[key] = kind
        record = {'coordinate_model': model, 'label_chain': chain, 'auth_chain': auth_chain,
                  'entity_id': entity_id, 'entity_type': etype, 'polymer_type': ptype,
                  'entity_kind': kind, 'atom_rows': len(group_atoms),
                  'heavy_atoms': sum(a['_heavy'] for a in group_atoms),
                  'metal_atoms': sum(a['_metal'] for a in group_atoms),
                  'observed_residue_groups': len({tuple(a.get(k) for k in RESIDUE_FIELDS) for a in group_atoms}),
                  'component_ids_json': encoded(components),
                  'biological_role': 'unresolved'}
        entity_records.append(record)
    nonpolymer_records = []
    water_groups = metal_only_groups = 0
    for number, (key, group_atoms) in enumerate(residue_groups.items(), start=1):
        first = group_atoms[0]
        group_key = tuple(first.get(k) for k in ('pdbx_PDB_model_num', 'label_asym_id', 'auth_asym_id', 'label_entity_id'))
        kind = kinds[group_key]
        comp = first.get('label_comp_id')
        heavy = [a for a in group_atoms if a['_heavy']]
        named_water = str(comp).upper() in WATER_NAMES and len(heavy) == 1 and str(heavy[0]['type_symbol']).upper() == 'O'
        is_water = kind == 'water_declared' or named_water
        # 금속 원소를 포함한 유기 리간드는 단원자 금속과 구분합니다.
        single_metal = kind == 'non_polymer' and len(heavy) == 1 and heavy[0]['_metal']
        water_groups += is_water
        metal_only_groups += single_metal
        if kind in ('polypeptide_declared', 'peptide_like_inferred', 'other_polymer_declared', 'polymer_type_unknown'):
            continue
        names = [a.get('label_atom_id') for a in group_atoms]
        elements = Counter(str(a.get('type_symbol') or '').upper() for a in group_atoms)
        nonpolymer_records.append({
            'residue_group_index': number, 'coordinate_model': first.get('pdbx_PDB_model_num'),
            'label_chain': first.get('label_asym_id'), 'auth_chain': first.get('auth_asym_id'),
            'entity_id': first.get('label_entity_id'), 'entity_kind': kind,
            'label_seq_id': first.get('label_seq_id'), 'auth_seq_id': first.get('auth_seq_id'),
            'insertion_code': first.get('pdbx_PDB_ins_code'), 'component_id': comp,
            'atom_rows': len(group_atoms), 'heavy_atoms': len(heavy),
            'metal_atoms': sum(a['_metal'] for a in group_atoms),
            'water_candidate': is_water, 'monatomic_metal_candidate': single_metal,
            'both_residue_numbers_missing': first.get('label_seq_id') is None and first.get('auth_seq_id') is None,
            'chem_comp_atom_rows': comp_atom_counts[comp], 'chem_comp_bond_rows': bond_counts[comp],
            'element_counts_json': encoded(dict(elements)), 'atom_names_json': encoded(names),
            'ligand_identity': 'unresolved'})
    missing_number_groups = sum(r['both_residue_numbers_missing'] for r in nonpolymer_records)
    models = {a.get('pdbx_PDB_model_num') for a in atoms}
    inferred_groups = sum(r['entity_kind'] == 'peptide_like_inferred' for r in entity_records)
    flags = []
    for name in ('unknown_element_atoms', 'invalid_coordinate_atoms', 'missing_or_invalid_occupancy_atoms',
                 'nonunit_occupancy_atoms', 'altloc_atoms', 'missing_model_id_atoms', 'missing_chain_id_atoms',
                 'missing_atom_name_atoms', 'missing_comp_id_atoms', 'unknown_entity_atoms', 'asym_entity_mismatch_atoms'):
        if counters[name]:
            flags.append(name)
    if len(models) != 1:
        flags.append('multiple_coordinate_models')
    if duplicate_rows:
        flags.append('duplicate_atom_identity_rows')
    if missing_number_groups:
        flags.append('nonpolymer_residue_numbers_missing')
    if inferred_groups:
        flags.append('polymer_type_inferred_from_components')
    if any(r['entity_kind'] in ('entity_type_unknown', 'polymer_type_unknown') for r in entity_records):
        flags.append('unresolved_entity_type')
    if not categories['_chem_comp_bond.']:
        flags.append('no_explicit_chem_comp_bonds')
    else:
        no_bonds = [r for r in nonpolymer_records if r['heavy_atoms'] > 1 and not r['water_candidate'] and not r['chem_comp_bond_rows']]
        if no_bonds:
            flags.append('some_nonpolymer_components_without_explicit_bonds')
    if any(r['heavy_atoms'] == 0 for r in nonpolymer_records):
        flags.append('nonpolymer_group_without_known_heavy_atoms')
    facts = {'input_sha256': hashlib.sha256(raw).hexdigest(), 'input_size_bytes': len(raw),
             'atom_rows': len(atoms), 'coordinate_model_count': len(models),
             'entity_chain_groups': len(entity_records), 'observed_residue_groups': len(residue_groups),
             'nonpolymer_residue_groups': len(nonpolymer_records), 'water_candidate_groups': water_groups,
             'monatomic_metal_candidate_groups': metal_only_groups,
             'duplicate_atom_identity_rows': duplicate_rows,
             'nonpolymer_groups_missing_residue_numbers': missing_number_groups,
             'peptide_like_inferred_groups': inferred_groups,
             'chem_comp_bond_rows': len(categories['_chem_comp_bond.']),
             'struct_conn_rows': len(categories['_struct_conn.']),
             'review_flags_json': encoded(flags), **dict(counters)}
    # 개별 화학 성분의 메타데이터와 명시적 연결 기록을 보존합니다.
    details = {'atom_site_columns': sorted(k for k in atoms[0] if not k.startswith('_')),
               'entities': categories['_entity.'], 'entity_polymers': categories['_entity_poly.'],
               'struct_asym': categories['_struct_asym.'], 'chemical_components': categories['_chem_comp.'],
               'chem_comp_bond_counts': {str(k): v for k, v in bond_counts.items()},
               'struct_conn': categories['_struct_conn.'], 'review_flags': flags,
               'notes': ['잔기 그룹은 식별자별 묶음이며 리간드 분자 또는 복사본 수를 확정한 값이 아닙니다.',
                         'polypeptide 유형만으로 수용체 단백질과 펩타이드 리간드를 구분하지 않습니다.',
                         '명시적 결합 기록이 없다고 실제 화학 결합이 없다는 뜻은 아닙니다.']}
    return facts, entity_records, nonpolymer_records, details


def load_atom_sets(roles_dir):
    """05번의 selected_atom_sets.jsonl을 pose별 수용체·리간드 원자 집합으로 정리합니다."""
    receptor = defaultdict(list)   # key -> [(chain, rows)]
    ligand = {}                    # key -> dict
    cif_meta = {}                  # key -> (cif_path, cif_sha256)
    with (roles_dir / 'selected_atom_sets.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            key = (str(o['system_id']), str(o['model']), int(o['seed']), int(o['sample']))
            cif_meta[key] = (o.get('cif_path'), o.get('cif_sha256'))
            rows_json = o.get('heavy_atom_site_rows_1based_json')
            rows = json.loads(rows_json) if rows_json else None
            flags = json.loads(o.get('role_review_flags_json') or '[]')
            if o.get('input_kind') == 'protein' and o.get('match_status') == 'id_sequence_consistent' \
                    and not flags and rows:
                receptor[key].append((o.get('observed_chain_id'), rows))
            elif o.get('input_kind') == 'ligand' and o.get('match_status') == 'id_composition_consistent' and rows:
                # eligible pose에서는 리간드 대응 체인 그룹이 하나이므로 마지막 값으로 덮어쓰지 않습니다.
                if key in ligand:
                    ligand[key] = 'multiple'
                else:
                    ligand[key] = {'chain': o.get('observed_chain_id'), 'rows': rows}
    return receptor, ligand, cif_meta


def read_atoms(cif_path, expected_sha, max_bytes):
    """CIF를 재검증 후 원자 표를 돌려줍니다. 원본은 수정하지 않습니다."""
    import gemmi
    raw, fp = roles.read_bytes(cif_path, max_bytes)
    if fp['sha256'] != expected_sha:
        raise ValueError('cif_changed_since_audit')
    block = gemmi.cif.read_string(raw.decode('utf-8')).sole_block()
    return audit.rows(block, '_atom_site.', MAX_ATOMS), fp


def pick_coords(atoms, rows_1based):
    """행 번호로 중원자의 좌표와 잔기 키를 추출합니다."""
    import gemmi
    import numpy as np
    total = len(atoms)
    coords, res_keys = [], []
    for r in rows_1based:
        if not isinstance(r, int) or r < 1 or r > total:
            raise ValueError('atom_site_row_out_of_range')
        a = atoms[r - 1]
        if gemmi.Element(str(a.get('type_symbol') or '').upper()).atomic_number <= 1:
            raise ValueError('non_heavy_atom_in_selected_rows')
        xyz = [audit.finite_number(a.get(k)) for k in ('Cartn_x', 'Cartn_y', 'Cartn_z')]
        if any(v is None for v in xyz):
            raise ValueError('invalid_coordinate')
        coords.append(xyz)
        res_keys.append(tuple(a.get(k) for k in audit.RESIDUE_FIELDS))
    return np.asarray(coords, dtype=np.float64), res_keys


# 07번의 read_atoms·pick_coords 는 audit.rows·audit.RESIDUE_FIELDS·
# audit.finite_number 를 부릅니다. audit 는 곧 04번이고, 그 셋이 위에 있습니다.
audit = types.SimpleNamespace(rows=rows, RESIDUE_FIELDS=RESIDUE_FIELDS, finite_number=finite_number)

# 07번의 read_atoms 는 roles.read_bytes 를 부릅니다. roles 는 곧 05번이고,
# 05번의 read_bytes 는 common/io.py 로 옮겼습니다.
roles = types.SimpleNamespace(read_bytes=read_bytes)
