#!/usr/bin/env python3
"""전체 생성 입력과 선정된 출력 구조의 역할 대응 근거를 기록합니다.

원본 구조·공유 환경·GT 평가 파일은 수정하거나 실행하지 않습니다.
화학 결합의 원자 대응, 생물학적 역할, 최종 feature 준비 완료를 확정하지 않습니다.
같은 폴더에 있는 03번과 04번 Python 파일의 읽기·경로 보호 함수를 재사용합니다.
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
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

_support_path = _paths.locate('04_audit_selected_structures.py')
_spec = importlib.util.spec_from_file_location('audit_support', _support_path)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)
helper = audit.helper
VERSION = 'input_roles_0.1.0'
OUT_NAME = '05_run_audit_input_roles'
# ---- 여러 단계가 함께 쓰는 부분은 src/ 에 있습니다 ----
# 입력 역할 판정은 08·20·21·22·27·41·42·43·46·47번이 그대로 씁니다. 예전에는 이 파일을
# 통째로 불러야 닿았고 이 파일은 다시 04 -> 03 을 불렀습니다. 공유되는 부분만
# src/inputs.py 로 옮기고 여기에는 같은 이름을 남깁니다.
_inputs = _paths.load_src('inputs')
KEYS = _inputs.KEYS
AA = _inputs.AA
REVIEW_AA = _inputs.REVIEW_AA
BLOCK_FLAGS = _inputs.BLOCK_FLAGS
safe_component = _inputs.safe_component
smiles_info = _inputs.smiles_info
parse_input = _inputs.parse_input
overlap_candidate = _inputs.overlap_candidate
inspect_input = _inputs.inspect_input
get_observed = _inputs.get_observed
match_entities = _inputs.match_entities
# ---- 여기까지 ----


# ---- 공통 모듈에서 가져옵니다 (Phase 3) ----
# 아래 이름들은 원래 이 파일에 있던 코드입니다. common/ 으로 옮기고 호환을 위해
# 같은 이름을 남깁니다. 부르는 쪽 코드는 바뀌지 않았습니다.
_io = _paths.load_common('io')
read_bytes = _io.read_bytes
j = _io.j
# ---- 여기까지 ----


def load_index(index_dir, expected):
    """전체 목록에서 식별자와 manifest 정보만 읽고 100개 조합을 재확인합니다."""
    import pyarrow.parquet as pq
    complete = json.loads((index_dir / 'RUN_COMPLETE.json').read_text())
    report = json.loads((index_dir / 'run_report.json').read_text())
    if complete.get('validation_passed') is not True or report.get('scope') != 'full':
        raise ValueError('정상 완료된 전체 pose 목록이 필요합니다.')
    metadata, masks = {}, defaultdict(int)
    count = 0
    columns = [*KEYS, 'manifest_path', 'manifest_sha256', 'status']
    for batch in pq.ParquetFile(index_dir / 'pose_index.parquet').iter_batches(
            batch_size=10000, columns=columns, use_threads=False):
        for row in batch.to_pylist():
            system = row['system_id']
            safe_component(system)
            combo = (row['model'], row['seed'], row['sample'])
            if row['status'] != 'ok' or combo not in helper.COMBO_INDEX:
                raise ValueError('전체 목록에 잘못된 조합 또는 오류 상태가 있습니다.')
            bit = 1 << helper.COMBO_INDEX[combo]
            if masks[system] & bit:
                raise ValueError('전체 목록에 pose 식별자 중복이 있습니다.')
            masks[system] |= bit
            meta = {k: row[k] for k in ('manifest_path', 'manifest_sha256')}
            if system in metadata and metadata[system] != meta:
                raise ValueError('동일 시스템의 manifest 정보가 일관되지 않습니다.')
            metadata[system] = meta
            count += 1
    if (len(metadata) != expected or count != expected * 100
            or count != complete.get('indexed_rows') or count != report.get('indexed_rows')
            or any(v != (1 << 100) - 1 for v in masks.values())):
        raise ValueError('전체 시스템 수 또는 시스템당 100개 pose 조합이 예상과 다릅니다.')
    return metadata


def run(args):
    """전체 입력 목록과 선정 pose의 대응 근거를 고정된 결과 폴더에 저장합니다."""
    started = time.perf_counter()
    out = helper.checked_path(helper.ALLOWED_ROOT / 'Scoring_Function/XGBoost_based/out/input_roles' / OUT_NAME)
    if out.exists():
        raise FileExistsError(f'기존 결과를 덮어쓰지 않습니다: {out}')
    helper.safe_mkdir(out)
    for name in ('tmp', 'cache'):
        helper.safe_mkdir(out / name)
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    print('OUTPUT_DIR:', out, flush=True)
    import gemmi
    import rdkit
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    sources = [helper.fingerprint(path) for path in (
        args.index_run / 'RUN_COMPLETE.json', args.index_run / 'run_report.json',
        args.index_run / 'pose_index.parquet', args.selection_run / 'RUN_COMPLETE.json',
        args.selection_run / 'selected_poses.parquet')]
    metadata = load_index(args.index_run, args.expected_systems)
    complete = json.loads((args.selection_run / 'RUN_COMPLETE.json').read_text())
    poses = pq.read_table(args.selection_run / 'selected_poses.parquet', use_threads=False).to_pylist()
    seen = {tuple(p[k] for k in KEYS) for p in poses}
    selected = {p['system_id'] for p in poses}
    expected_keys = {(s, m, 1, 0) for s in selected for m in helper.MODELS}
    if (complete.get('validation_passed') is not True or complete.get('outputs_written') is not True
            or len(selected) != args.expected_selected or len(poses) != len(seen)
            or seen != expected_keys or not selected <= metadata.keys()
            or complete.get('selected_systems') != len(selected)
            or complete.get('selected_poses') != len(poses)):
        raise ValueError('선정 목록의 시스템 수·중복·네 모델 조합을 확인하세요.')
    for p in poses:
        if p.get('status') != 'ok' or any(p[k] != metadata[p['system_id']][k] for k in ('manifest_path', 'manifest_sha256')):
            raise ValueError('선정 목록과 전체 목록의 manifest 정보 또는 상태가 다릅니다.')
    system_rows, entity_rows, cache, details, input_sources = [], [], {}, [], []
    for number, (system, meta) in enumerate(sorted(metadata.items()), 1):
        try:
            row, entities, detail = inspect_input(system, meta, args.max_input_mib * 1024**2, args.short_protein_limit)
            entity_rows.extend(entities)
            details.append(detail)
            input_sources.extend([detail['manifest_source'], detail['input_source']])
            if system in selected:
                cache[system] = (row, entities)
        except Exception as exc:
            row = {'system_id': system, 'status': 'error', 'review_flags_json': '[]',
                   'error_message': f'{type(exc).__name__}: {exc}'}
        system_rows.append(row)
        if number % 250 == 0 or number == len(metadata):
            print(f'입력 점검: {number}/{len(metadata)}개', flush=True)
    pose_rows, mapping_rows, observed_rows = [], [], []
    for number, pose in enumerate(poses, 1):
        ids = {k: pose[k] for k in KEYS}
        record = {**ids, 'input_path': pose['input_path'], 'status': 'audited',
                  'observed_ligand_copies': None, 'ligand_copy_status': 'not_chemically_resolved',
                  'chemical_atom_mapping_status': 'not_performed',
                  'pair_geometry_status': 'hold', 'error_message': None}
        try:
            if pose['system_id'] not in cache:
                raise ValueError('이 시스템의 입력 정의 점검에 실패했습니다.')
            system_row, entities = cache[pose['system_id']]
            facts, e_rows, r_rows, cif_details = audit.inspect_cif(
                Path(pose['input_path']), args.max_cif_mib * 1024**2, 250000,
                pose.get('file_size_bytes'), pose.get('file_mtime_ns'))
            observed = get_observed(Path(pose['input_path']), facts, e_rows, args.max_cif_mib * 1024**2)
            matches = match_entities(entities, observed)
            input_flags = json.loads(system_row['review_flags_json'])
            blockers = set(cif_details['review_flags']) & BLOCK_FLAGS
            if any(m['match_status'] not in ('id_sequence_consistent', 'id_composition_consistent') for m in matches):
                blockers.add('input_output_mapping_unresolved')
            if any(json.loads(e['role_review_flags_json']) for e in entities):
                blockers.add('receptor_role_review')
            for f in ('no_input_ligand', 'no_input_protein', 'multiple_input_ligands_need_instance_policy',
                      'other_input_polymer_role_review', 'disconnected_ligand_input',
                      'explicit_input_crosslinks_need_review'):
                if f in input_flags:
                    blockers.add(f)
            matched_ids = {m['observed_chain_id'] for m in matches if m['observed_chain_id']}
            extra = [o['label_chain'] for o in observed if o['label_chain'] not in matched_ids]
            if extra:
                blockers.add('unassigned_output_entities')
            if cif_details['struct_conn']:
                blockers.add('output_connections_need_review')
            matched_ligands = [m for m in matches if m['input_kind'] == 'ligand' and m['match_status'] == 'id_composition_consistent']
            if any(m['observed_residue_groups'] != 1 for m in matched_ligands):
                blockers.add('ligand_spans_multiple_residue_groups')
            record.update(
                cif_sha256=facts['input_sha256'], manifest_ligand_copies=system_row['manifest_ligand_copies'],
                input_ligand_copies=system_row['input_ligand_copies'],
                matched_ligand_chain_groups=len(matched_ligands),
                observed_nonpolymer_residue_groups=facts['nonpolymer_residue_groups'],
                water_candidate_groups=facts['water_candidate_groups'],
                monatomic_metal_candidate_groups=facts['monatomic_metal_candidate_groups'],
                water_feature_status='explicit_water_not_observed' if not facts['water_candidate_groups'] else 'requires_extractor',
                input_review_flags_json=system_row['review_flags_json'],
                cif_review_flags_json=facts['review_flags_json'],
                unassigned_output_chain_ids_json=j(extra), blocking_reasons_json=j(sorted(blockers)),
                pair_geometry_status='hold' if blockers else 'eligible_after_policy_review')
            provenance = {**ids, 'cif_path': pose['input_path'], 'cif_sha256': facts['input_sha256']}
            mapping_rows.extend({**provenance, **m} for m in matches)
            observed_rows.extend({**provenance, **o} for o in observed)
        except Exception as exc:
            record.update(status='error', error_message=f'{type(exc).__name__}: {exc}')
        pose_rows.append(record)
        if number % 20 == 0 or number == len(poses):
            print(f'선정 구조 대응: {number}/{len(poses)}개', flush=True)
    audit.save_csv(out / 'system_input_audit.csv', system_rows, ('system_id', 'status'))
    audit.save_csv(out / 'input_entities.csv', entity_rows, ('system_id', 'input_chain_id'))
    audit.save_csv(out / 'selected_pose_roles.csv', pose_rows, KEYS)
    # 원자 행 번호 목록은 큰 CSV 셀을 피하기 위해 JSONL에만 보존합니다.
    compact = [{k: v for k, v in r.items() if k != 'heavy_atom_site_rows_1based_json'} for r in mapping_rows]
    audit.save_csv(out / 'selected_entity_mapping.csv', compact, (*KEYS, 'input_chain_id'))
    for filename, rows in [('input_details.jsonl', details), ('selected_atom_sets.jsonl', mapping_rows),
                           ('selected_observed_entities.jsonl', observed_rows)]:
        with helper.checked_path(out / filename).open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(j(row) + '\n')
    counts = Counter()
    for row in system_rows:
        for flag in set(json.loads(row.get('review_flags_json', '[]'))):
            counts[('system', 'all', flag)] += 1
    for row in pose_rows:
        for flag in set(json.loads(row.get('blocking_reasons_json', '[]'))):
            counts[('selected_pose', row['model'], flag)] += 1
    review = [{'scope': scope, 'model': model, 'reason': flag, 'count': count}
              for (scope, model, flag), count in sorted(counts.items())]
    audit.save_csv(out / 'review_summary.csv', review, ('scope', 'model', 'reason', 'count'))
    changed = []
    for source in sources + input_sources:
        try:
            info = Path(source['path']).stat()
            if (info.st_size, info.st_mtime_ns) != (source['size_bytes'], source['mtime_ns']):
                changed.append(source['path'])
        except OSError:
            changed.append(source['path'])
    system_errors = sum(r['status'] == 'error' for r in system_rows)
    pose_errors = sum(r['status'] == 'error' for r in pose_rows)
    status = 'AUDIT_COMPLETE' if not system_errors and not pose_errors and not changed else 'CHECK_REQUIRED'
    report = {
        'version': VERSION, 'status': status, 'output_dir': str(out), 'sources': sources,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'support_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (_support_path, audit._support_path)},
        'python': sys.executable, 'gemmi_version': gemmi.__version__, 'rdkit_version': rdkit.__version__,
        'pyarrow_version': pa.__version__, 'systems': len(system_rows), 'system_errors': system_errors,
        'selected_poses': len(pose_rows), 'pose_errors': pose_errors,
        'manifest_input_copy_mismatches': sum(r.get('copy_count_match') is False for r in system_rows),
        'systems_with_role_review': sum(bool(json.loads(r.get('role_review_protein_ids_json', '[]'))) for r in system_rows),
        'pair_geometry_states': dict(Counter(r['pair_geometry_status'] for r in pose_rows)),
        'changed_sources': changed, 'review_summary': review, 'elapsed_seconds': time.perf_counter() - started,
        'gt_used': False, 'coordinates_modified': False, 'chemical_atom_mapping_performed': False,
        'all_pose_features_extracted': False, 'short_protein_review_limit': args.short_protein_limit,
        'limitations': [
            '현재 저장된 생성 입력을 조사하며 실제 실행 당시 최종 모델 입력임을 증명하지 않습니다.',
            '전체 시스템 입력을 조사하지만 출력 구조 대응은 선정된 160개에 한정합니다.',
            '리간드 조성 일치는 결합 차수·입체화학 또는 생물학적 역할의 검증이 아닙니다.',
            '짧은 서열 기준과 설명 문자열 겹침은 검토 후보를 찾는 규칙이며 삭제·제외 판정이 아닙니다.',
            'eligible_after_policy_review는 좌표 기반 계산 후보이며 feature 준비 완료 또는 좋은 pose라는 뜻이 아닙니다.',
            '원자 집합은 CIF SHA256과 1부터 시작하는 atom_site 행 번호로 식별합니다.',
            '화학적 분자 경계를 확정하지 않아 observed_ligand_copies는 비워 두고 대응 체인 그룹 수를 별도로 기록합니다.',
            '런타임 MSA 기록과 GT 평가 점수는 역할 판정에 사용하지 않습니다.']}
    helper.write_json(out / 'audit_report.json', report)
    helper.write_json(out / 'RUN_COMPLETE.json', {'outputs_written': True, 'audit_finished': True,
        'status': status, 'system_errors': system_errors, 'pose_errors': pose_errors,
        'all_features_ready': False, 'sources_unchanged': not changed})
    print('STATUS:', status, flush=True)
    print('SYSTEMS:', len(system_rows), flush=True)
    print('SYSTEM_ERRORS:', system_errors, flush=True)
    print('SELECTED_POSES:', len(pose_rows), flush=True)
    print('POSE_ERRORS:', pose_errors, flush=True)
    print('MANIFEST_INPUT_COPY_MISMATCHES:', report['manifest_input_copy_mismatches'], flush=True)
    print('SYSTEMS_WITH_ROLE_REVIEW:', report['systems_with_role_review'], flush=True)
    print('PAIR_GEOMETRY:', j(report['pair_geometry_states']), flush=True)
    print('CHEMICAL_ATOM_MAPPING: NOT_PERFORMED', flush=True)
    return 0 if status == 'AUDIT_COMPLETE' else 2


def main():
    """입력 위치와 읽기 상한을 지정하며 출력 위치는 사용자 경로로 고정합니다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index-run', type=Path, default=helper.DEFAULT_INDEX)
    parser.add_argument('--selection-run', type=Path, default=audit.DEFAULT_SELECTION)
    parser.add_argument('--expected-systems', type=int, default=4603)
    parser.add_argument('--expected-selected', type=int, default=40)
    parser.add_argument('--max-input-mib', type=int, default=64)
    parser.add_argument('--max-cif-mib', type=int, default=128)
    parser.add_argument('--short-protein-limit', type=int, default=30)
    args = parser.parse_args()
    if any(getattr(args, k) < 1 for k in ('expected_systems', 'expected_selected', 'max_input_mib', 'max_cif_mib', 'short_protein_limit')):
        parser.error('개수·크기·검토 길이 상한은 양수여야 합니다.')
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
