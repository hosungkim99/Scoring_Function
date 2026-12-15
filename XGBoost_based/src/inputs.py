#!/usr/bin/env python3
"""입력 역할 판정 — 어떤 사슬이 단백질이고 어떤 것이 리간드인가. 03·05번에서 옮겼습니다.

06·08·20·21·22·27·41·42·43·46·47번이 이 판정을 그대로 씁니다. 예전에는 05번을 통째로
불러서 닿았고, 05번은 다시 04번을, 04번은 03번을 불렀습니다. 공유되는 부분만 여기로
옮겨 그 세 단계를 없앴습니다.

    03번에서  MODELS · COMBOS · COMBO_INDEX
    05번에서  KEYS · AA · REVIEW_AA · BLOCK_FLAGS 와
              safe_component · smiles_info · parse_input · overlap_candidate ·
              inspect_input · get_observed · match_entities

함수 본문은 그대로 옮겼습니다. 단 get_observed 안의 두 곳은 찾는 자리만 바꿨습니다
(04번을 거쳐 보던 것을 원래 주인인 common/structure.py 에서 바로 봅니다):

    audit.rows            -> _structure.rows
    audit.RESIDUE_FIELDS  -> _structure.RESIDUE_FIELDS

쓰는 쪽:
    _inputs = _paths.load_src('inputs')
    inspect_input = _inputs.inspect_input
"""
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

_paths_file = next((d / 'pipeline' / 'common' / 'paths.py'
                    for d in Path(__file__).resolve().parents
                    if (d / 'pipeline' / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('pipeline/common/paths.py 를 찾지 못했습니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)

_io = _paths.load_common('io')
_structure = _paths.load_common('structure')
_matrix = _paths.load_src('matrix')

j = _io.j
read_bytes = _io.read_bytes

# 이미 검증을 통과한 기존 전체 목록을 이동하거나 재계산하지 않고 읽습니다.
# 03번 안에서는 ALLOWED_ROOT 부터 적었습니다. 가리키는 폴더는 같습니다.
DEFAULT_INDEX = _matrix.BASE / 'pose_index' / '20261019T054512Z_74cd3e83'


MODELS = ('af3', 'bt2', 'of3', 'pt2')


COMBOS = [(m, s, p) for m in MODELS for s in range(1, 6) for p in range(5)]


COMBO_INDEX = {key: i for i, key in enumerate(COMBOS)}


KEYS = ('system_id', 'model', 'seed', 'sample')


AA = dict(zip(
    'ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
    'ARNDCQEGHILKMFPSTWYV'))


# 이 표는 화학적 동일성 판정이 아니라 추가 검토 후보를 찾는 데만 사용합니다.
REVIEW_AA = {**AA, 'TPO': 'T', 'SEP': 'S', 'PTR': 'Y', 'MSE': 'M'}


BLOCK_FLAGS = {
    'unknown_element_atoms', 'invalid_coordinate_atoms',
    'missing_or_invalid_occupancy_atoms', 'nonunit_occupancy_atoms', 'altloc_atoms',
    'missing_model_id_atoms', 'missing_chain_id_atoms', 'missing_atom_name_atoms',
    'missing_comp_id_atoms', 'unknown_entity_atoms', 'asym_entity_mismatch_atoms',
    'multiple_coordinate_models', 'duplicate_atom_identity_rows', 'unresolved_entity_type',
}


def safe_component(value):
    """메타데이터 값으로 상위 디렉터리나 다른 파일을 탐색하지 못하게 합니다."""
    if not isinstance(value, str) or not value or value in ('.', '..') or '/' in value or '\\' in value:
        raise ValueError(f'경로 구성에 사용할 수 없는 값: {value!r}')
    return value


def smiles_info(smiles):
    """입력 SMILES의 조성만 계산하며 좌표를 만들거나 결합을 출력 원자에 배정하지 않습니다."""
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles:
        return {'chemistry_status': 'smiles_unavailable', 'heavy_elements_json': None,
                'heavy_atoms': None, 'fragment_count': None, 'canonical_smiles': None}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        return {'chemistry_status': 'smiles_invalid_or_unspecified_atoms',
                'heavy_elements_json': None, 'heavy_atoms': None,
                'fragment_count': None, 'canonical_smiles': None}
    counts = Counter(a.GetSymbol().upper() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    return {'chemistry_status': 'input_graph_parsed', 'heavy_elements_json': j(dict(counts)),
            'heavy_atoms': sum(counts.values()), 'fragment_count': len(Chem.GetMolFrags(mol)),
            'canonical_smiles': Chem.MolToSmiles(mol)}


def parse_input(data, system):
    """AF3 형식의 단일·복수 ID를 인스턴스별로 펼치고 지원 밖 구문은 거부합니다."""
    if not isinstance(data, dict) or data.get('dialect') != 'alphafold3':
        raise ValueError('지원하는 입력은 dialect=alphafold3인 객체입니다.')
    sequences = data.get('sequences')
    if not isinstance(sequences, list) or not sequences:
        raise ValueError('sequences 목록이 없거나 비어 있습니다.')
    entities, seen = [], set()
    for number, item in enumerate(sequences):
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError('sequences 항목에 분자 종류가 하나만 있어야 합니다.')
        kind, value = next(iter(item.items()))
        if kind not in ('protein', 'ligand', 'dna', 'rna') or not isinstance(value, dict):
            raise ValueError(f'지원하지 않는 입력 분자 구문: {kind}')
        ids = value.get('id')
        ids = [ids] if isinstance(ids, str) else ids
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError('입력 ID는 문자열 또는 비어 있지 않은 문자열 목록이어야 합니다.')
        # 별도 개수 필드의 의미를 추측하여 복사본 수를 확정하지 않습니다.
        if any(k in value for k in ('count', 'copies', 'numCopies')):
            raise ValueError('ID 외 복사본 수 지정 구문은 별도 확인이 필요합니다.')
        seq = value.get('sequence', '')
        if kind in ('protein', 'dna', 'rna') and (not isinstance(seq, str) or not seq):
            raise ValueError('폴리머 입력 서열이 없습니다.')
        chem = smiles_info(value.get('smiles')) if kind == 'ligand' else {}
        if kind == 'ligand' and not value.get('smiles') and not value.get('ccdCodes'):
            raise ValueError('리간드 SMILES와 CCD 정의가 모두 없습니다.')
        for chain in ids:
            if chain in seen:
                raise ValueError(f'입력 체인 ID 중복: {chain}')
            seen.add(chain)
            entities.append({
                'system_id': system, 'input_entry_index': number, 'input_chain_id': chain,
                'input_kind': kind, 'sequence': seq, 'sequence_length': len(seq),
                'smiles': value.get('smiles'), 'ccd_codes_json': j(value.get('ccdCodes', [])),
                'description': value.get('description', ''),
                'modifications_json': j(value.get('modifications', [])),
                'input_fields_json': j(sorted(value)), 'role_review_flags_json': '[]', **chem})
    return entities


def overlap_candidate(sequence, description):
    """리간드 설명과 서열의 겹침 가능성만 찾고 동일 분자라고 확정하지 않습니다."""
    if not isinstance(description, str) or '-' not in description:
        return False
    tokens = description.upper().split('-')
    if len(tokens) != len(sequence):
        return False
    template = ''.join(REVIEW_AA.get(token, 'X') for token in tokens)
    known = [(a, b) for a, b in zip(sequence.upper(), template) if a != 'X' and b != 'X']
    return len(known) >= 3 and all(a == b for a, b in known)


def inspect_input(system, meta, max_bytes, short_limit):
    """manifest와 생성 입력을 비교하고 모호한 역할을 별도로 표시합니다."""
    manifest_path = Path(meta['manifest_path'])
    raw, manifest_fp = read_bytes(manifest_path, max_bytes)
    if manifest_fp['sha256'] != meta['manifest_sha256']:
        raise ValueError('전체 목록 작성 이후 manifest 내용이 변경됐습니다.')
    manifest = json.loads(raw)
    if manifest.get('system_id') != system:
        raise ValueError('manifest의 system_id가 전체 목록과 다릅니다.')
    variant = safe_component(manifest['sto']) + '+' + safe_component(manifest['ligand_ccd'])
    input_path = manifest_path.parent / 'inputs' / variant / 'af3_msa' / 'input.json'
    raw, input_fp = read_bytes(input_path, max_bytes)
    data = json.loads(raw)
    entities = parse_input(data, system)
    proteins = [e for e in entities if e['input_kind'] == 'protein']
    ligands = [e for e in entities if e['input_kind'] == 'ligand']
    flags = []
    count = manifest.get('ligand_copies')
    try:
        if isinstance(count, bool) or float(count) < 0 or not float(count).is_integer():
            raise ValueError()
        count = int(count)
    except (ValueError, TypeError, OverflowError):
        count = None
        flags.append('manifest_copy_count_invalid')
    if count is not None and count != len(ligands):
        flags.append('manifest_input_copy_mismatch')
    if not ligands:
        flags.append('no_input_ligand')
    if len(ligands) > 1:
        flags.append('multiple_input_ligands_need_instance_policy')
    if not proteins:
        flags.append('no_input_protein')
    if any(e['input_kind'] not in ('protein', 'ligand') for e in entities):
        flags.append('other_input_polymer_role_review')
    for protein in proteins:
        pflags = []
        # 길이 기준은 검토 대상을 넓게 찾기 위한 값이며 리간드 판정 기준이 아닙니다.
        if protein['sequence_length'] <= short_limit:
            pflags.append('short_protein_role_review')
        descriptions = [e['description'] or manifest.get('ligand_ccd', '') for e in ligands]
        if any(overlap_candidate(protein['sequence'], desc) for desc in descriptions):
            pflags.append('protein_ligand_sequence_overlap_candidate')
        if json.loads(protein['modifications_json']):
            pflags.append('input_protein_modifications_need_review')
        protein['role_review_flags_json'] = j(pflags)
        flags.extend(pflags)
    if any(e.get('chemistry_status') != 'input_graph_parsed' for e in ligands):
        flags.append('ligand_composition_unavailable')
    if any(e.get('fragment_count', 0) and e['fragment_count'] > 1 for e in ligands):
        flags.append('disconnected_ligand_input')
    if data.get('bondedAtomPairs'):
        flags.append('explicit_input_crosslinks_need_review')
    row = {'system_id': system, 'status': 'parsed', 'manifest_path': str(manifest_path),
           'manifest_sha256': manifest_fp['sha256'], 'input_json_path': str(input_path),
           'input_json_sha256': input_fp['sha256'], 'input_version': data.get('version'),
           'manifest_ligand_copies': count, 'input_ligand_copies': len(ligands),
           'input_protein_copies': len(proteins), 'manifest_ligand_ccd': manifest.get('ligand_ccd'),
           'copy_count_match': count == len(ligands) if count is not None else None,
           'role_review_protein_ids_json': j([e['input_chain_id'] for e in proteins if json.loads(e['role_review_flags_json'])]),
           'review_flags_json': j(sorted(set(flags))), 'error_message': None}
    detail = {'system_id': system, 'manifest_source': manifest_fp, 'input_source': input_fp,
              'input_dialect': data.get('dialect'), 'input_version': data.get('version'),
              'input_top_level_keys': sorted(data), 'input_model_seeds': data.get('modelSeeds'),
              'bonded_atom_pairs': data.get('bondedAtomPairs'),
              'gen_input_flags': manifest.get('gen_input_flags'),
              'input_role_definition': 'protein/ligand 등 입력 구분이며 생물학적 역할을 확정하지 않음'}
    return row, entities, detail


def get_observed(path, facts, entity_rows, max_bytes):
    """출력 원자의 행 순서와 원래 식별자를 보존하며 체인별 좌표 집합을 요약합니다."""
    import gemmi
    raw, fp = read_bytes(path, max_bytes)
    if fp['sha256'] != facts['input_sha256']:
        raise ValueError('CIF 점검 중 파일 내용이 변경됐습니다.')
    block = gemmi.cif.read_string(raw.decode('utf-8')).sole_block()
    atoms = _structure.rows(block, '_atom_site.', 250000)
    groups = defaultdict(list)
    for i, atom in enumerate(atoms):
        key = tuple(atom.get(k) for k in ('pdbx_PDB_model_num', 'label_asym_id', 'auth_asym_id', 'label_entity_id'))
        groups[key].append((i + 1, atom))
    result = []
    for entity in entity_rows:
        key = tuple(entity[k] for k in ('coordinate_model', 'label_chain', 'auth_chain', 'entity_id'))
        indexed = groups[key]
        residues = {}
        heavy = Counter()
        atom_indices = []
        for i, atom in indexed:
            residues.setdefault(tuple(atom.get(k) for k in _structure.RESIDUE_FIELDS), atom.get('label_comp_id'))
            element = gemmi.Element(str(atom.get('type_symbol') or ''))
            if element.atomic_number > 1:
                heavy[element.name.upper()] += 1
                atom_indices.append(i)
        seq = ''.join(AA.get(str(comp).upper(), 'X') for comp in residues.values())
        result.append({**entity, 'observed_sequence': seq,
                       'heavy_elements_json': j(dict(heavy)),
                       'heavy_atom_site_rows_1based_json': j(atom_indices),
                       'nonstandard_residue_count': sum(str(comp).upper() not in AA for comp in residues.values())})
    return result


def match_entities(entities, observed):
    """ID와 서열 또는 조성의 일치 근거를 기록하며 화학적 원자 대응은 완료하지 않습니다."""
    matches = []
    for entity in entities:
        kind = entity['input_kind']
        same_id = [o for o in observed if o['label_chain'] == entity['input_chain_id']]
        compatible = []
        for o in observed:
            if kind == 'protein':
                good = o['entity_kind'] in ('polypeptide_declared', 'peptide_like_inferred')
                good = good and o['observed_sequence'] == entity['sequence']
            elif kind == 'ligand' and entity.get('heavy_elements_json'):
                good = (o['entity_kind'] == 'non_polymer'
                        and o['heavy_elements_json'] == entity['heavy_elements_json'])
            else:
                good = False
            if good:
                compatible.append(o)
        direct = [o for o in compatible if o in same_id]
        chosen = direct[0] if len(direct) == 1 else None
        if chosen:
            state = 'id_sequence_consistent' if kind == 'protein' else 'id_composition_consistent'
        elif len(compatible) == 1:
            state = 'unique_candidate_id_unconfirmed'
        elif len(compatible) > 1:
            state = 'ambiguous_candidates'
        elif same_id:
            state = 'id_found_content_unconfirmed'
        else:
            state = 'no_supported_candidate'
        matches.append({
            'input_chain_id': entity['input_chain_id'], 'input_kind': kind,
            'match_status': state, 'observed_chain_id': chosen['label_chain'] if chosen else None,
            'compatible_chain_ids_json': j([o['label_chain'] for o in compatible]),
            'same_id_found': bool(same_id),
            'observed_residue_groups': chosen['observed_residue_groups'] if chosen else None,
            'observed_heavy_atoms': chosen['heavy_atoms'] if chosen else None,
            'heavy_atom_site_rows_1based_json': chosen['heavy_atom_site_rows_1based_json'] if chosen else None,
            'chemical_atom_mapping_status': 'not_performed',
            'role_review_flags_json': entity['role_review_flags_json']})
    # 동일 출력 체인이 둘 이상의 입력에 배정되는 경우에는 어느 쪽도 확정하지 않습니다.
    assigned = Counter(m['observed_chain_id'] for m in matches if m['observed_chain_id'])
    for m in matches:
        if m['observed_chain_id'] and assigned[m['observed_chain_id']] > 1:
            m.update(match_status='ambiguous_reused_output_chain', observed_chain_id=None,
                     heavy_atom_site_rows_1based_json=None)
    return matches
