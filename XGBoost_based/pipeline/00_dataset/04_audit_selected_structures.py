#!/usr/bin/env python3
"""선정한 예측 CIF의 입력 표현을 읽기 전용으로 점검합니다.

단백질 수용체와 펩타이드 리간드의 역할이나 리간드 복사본 수를 확정하지 않습니다.
구조를 수정하지 않고 좌표·식별자·entity·잔기·명시적 결합 정보의 상태를 기록합니다.
같은 폴더의 03_select_representative_systems.py에서 경로 보호·저장 함수를 재사용합니다.
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

# 이전 단계의 경로 보호 함수를 재사용하며 해당 파일의 main은 실행하지 않습니다.
# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('common/paths.py 를 찾지 못했습니다. pipeline/ 안에서 실행해야 합니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)

_support_path = _paths.locate('03_select_representative_systems.py')
_spec = importlib.util.spec_from_file_location('selection_support', _support_path)
helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helper)
DEFAULT_SELECTION = helper.ALLOWED_ROOT / 'Scoring_Function/XGBoost_based/out/representative_systems/03_run_select_representative_systems'
VERSION = 'structure_audit_0.1.0'
# ---- 공통 모듈에서 가져옵니다 (Phase 3) ----
# 아래 이름들은 원래 이 파일에 있던 코드입니다. common/ 으로 옮기고 호환을 위해
# 같은 이름을 남깁니다. 부르는 쪽 코드는 바뀌지 않았습니다.
_io = _paths.load_common('io')
encoded = _io.encoded
save_csv = _io.save_csv
_structure = _paths.load_common('structure')
RESIDUE_FIELDS = _structure.RESIDUE_FIELDS
WATER_NAMES = _structure.WATER_NAMES
clean = _structure.clean
rows = _structure.rows
entity_kind = _structure.entity_kind
finite_number = _structure.finite_number
inspect_cif = _structure.inspect_cif
# ---- 여기까지 ----
IDENTIFIERS = ('system_id', 'model', 'seed', 'sample')


def run(args):
    """선정 목록을 검증한 뒤 구조를 하나씩 읽고 점검 결과를 저장합니다."""
    import gemmi
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    started = time.perf_counter()
    paths = [args.selection_run / name for name in ('RUN_COMPLETE.json', 'selection_report.json',
                                                   'selected_systems.csv', 'selected_poses.parquet')]
    sources = [helper.fingerprint(path) for path in paths]
    complete = json.loads(paths[0].read_text())
    selection = json.loads(paths[1].read_text())
    if complete.get('validation_passed') is not True or complete.get('outputs_written') is not True:
        raise ValueError('선정 단계의 정상 완료 기록이 없습니다.')
    with paths[2].open(newline='', encoding='utf-8-sig') as handle:
        system_rows = list(csv.DictReader(handle))
    systems = {r['system_id']: r for r in system_rows}
    poses = pq.read_table(paths[3], use_threads=False).to_pylist()
    if len(systems) != len(system_rows) or len(systems) != complete.get('selected_systems') or len(poses) != complete.get('selected_poses'):
        raise ValueError('선정 결과의 시스템·pose 수가 완료 기록과 다릅니다.')
    if selection.get('validation_passed') is not True or len(poses) != 4 * len(systems):
        raise ValueError('시스템당 네 모델의 선정 기록이 필요합니다.')
    seen = set()
    for pose in poses:
        key = tuple(pose[k] for k in IDENTIFIERS)
        if key in seen or pose['system_id'] not in systems or pose.get('status') != 'ok':
            raise ValueError('선정 pose에 중복·알 수 없는 시스템·오류 상태가 있습니다.')
        if pose['model'] not in helper.MODELS or pose['seed'] != 1 or pose['sample'] != 0:
            raise ValueError('이번 점검은 모델별 seed 1, sample 0 기준 목록을 사용합니다.')
        seen.add(key)
    parent = helper.safe_mkdir(helper.ALLOWED_ROOT / 'Scoring_Function/XGBoost_based/out/structure_audit')
    out = helper.checked_path(parent / '04_run_audit_selected_structures')
    if out.exists():
        raise FileExistsError(f'기존 결과를 덮어쓰지 않습니다: {out}')
    out.mkdir()
    for name in ('tmp', 'cache'):
        helper.safe_mkdir(out / name)
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    print('OUTPUT_DIR:', out, flush=True)
    pose_rows, entity_rows, residue_rows = [], [], []
    manifest_cache = {}
    flags_by_model = Counter()
    with helper.checked_path(out / 'structure_details.jsonl').open('x', encoding='utf-8') as details_file:
        for position, pose in enumerate(poses, start=1):
            begin = time.perf_counter()
            ids = {key: pose[key] for key in IDENTIFIERS}
            meta = systems[pose['system_id']]
            record = {**ids, 'input_path': pose['input_path'], 'ligand_class': meta['ligand_class'],
                      'manifest_ligand_ccd': meta['manifest_ligand_ccd'],
                      'manifest_ligand_copies': meta['manifest_ligand_copies'],
                      'status': 'parsed', 'error_type': None, 'error_message': None}
            try:
                manifest_path = Path(pose['manifest_path'])
                if str(manifest_path) not in manifest_cache:
                    raw_manifest = manifest_path.read_bytes()
                    manifest_cache[str(manifest_path)] = (hashlib.sha256(raw_manifest).hexdigest(), json.loads(raw_manifest))
                digest, manifest = manifest_cache[str(manifest_path)]
                if digest != pose['manifest_sha256'] or digest != meta['manifest_sha256']:
                    raise ValueError('선정 이후 manifest 내용이 변경됐습니다.')
                if manifest.get('system_id') != pose['system_id']:
                    raise ValueError('manifest의 시스템 ID가 목록과 다릅니다.')
                facts, entities, residues, details = inspect_cif(Path(pose['input_path']),
                    args.max_input_mib * 1024 * 1024, args.max_atoms,
                    pose.get('file_size_bytes'), pose.get('file_mtime_ns'))
                record.update(facts)
                entity_rows.extend({**ids, **row} for row in entities)
                residue_rows.extend({**ids, **row} for row in residues)
                for flag in details['review_flags']:
                    flags_by_model[(pose['model'], flag)] += 1
                details_file.write(encoded({**ids, 'input_path': pose['input_path'], 'details': details}) + '\n')
            except Exception as exc:
                record.update(status='error', error_type=type(exc).__name__, error_message=str(exc))
                details_file.write(encoded({**ids, 'status': 'error', 'error_type': type(exc).__name__, 'error_message': str(exc)}) + '\n')
            record['elapsed_seconds'] = time.perf_counter() - begin
            pose_rows.append(record)
            if position % 20 == 0 or position == len(poses):
                print(f'구조 점검: {position}/{len(poses)}개', flush=True)
    save_csv(out / 'pose_audit.csv', pose_rows, IDENTIFIERS)
    save_csv(out / 'entity_audit.csv', entity_rows, IDENTIFIERS)
    save_csv(out / 'nonpolymer_residue_audit.csv', residue_rows, IDENTIFIERS)
    flag_rows = [{'model': model, 'review_flag': flag, 'pose_count': count}
                 for (model, flag), count in sorted(flags_by_model.items())]
    save_csv(out / 'review_summary.csv', flag_rows, ('model', 'review_flag', 'pose_count'))
    changed = []
    for source in sources:
        now = Path(source['path']).stat()
        if (now.st_size, now.st_mtime_ns) != (source['size_bytes'], source['mtime_ns']):
            changed.append(source['path'])
    errors = [row for row in pose_rows if row['status'] == 'error']
    review_count = sum(bool(json.loads(row.get('review_flags_json', '[]'))) for row in pose_rows)
    report = {'version': VERSION, 'sources': sources, 'output_dir': str(out),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'support_script_sha256': hashlib.sha256(_support_path.read_bytes()).hexdigest(),
              'python_executable': sys.executable, 'gemmi_version': gemmi.__version__, 'pyarrow_version': pa.__version__,
              'pose_count': len(poses), 'parsed': len(poses) - len(errors), 'errors': len(errors),
              'review_pose_count': review_count, 'review_summary': flag_rows, 'error_rows': errors,
              'selected_inputs_changed': changed, 'elapsed_seconds': time.perf_counter() - started,
              'max_input_mib': args.max_input_mib, 'max_atoms': args.max_atoms,
              'gt_used': False, 'coordinates_modified': False, 'ligand_assignment_completed': False,
              'notes': ['parsed는 파일을 읽고 요약했다는 뜻이며 구조의 타당성 또는 feature 준비 완료를 뜻하지 않습니다.',
                        '검토 표시는 입력 처리 정책을 정하기 위한 정보이며 곧바로 나쁜 pose라는 뜻이 아닙니다.',
                        '수소·대체 위치·여러 좌표 모델은 삭제하거나 선택하지 않고 그대로 집계합니다.',
                        '실제 리간드 분자와 복사본 수는 이 단계에서 확정하지 않습니다.']}
    helper.write_json(out / 'audit_report.json', report)
    helper.write_json(out / 'RUN_COMPLETE.json', {'outputs_written': True, 'audit_finished': True,
                      'parsed': report['parsed'], 'errors': len(errors), 'selected_inputs_unchanged': not changed})
    print('STATUS:', 'AUDIT_COMPLETE' if not errors and not changed else 'CHECK_REQUIRED', flush=True)
    print('PARSED:', report['parsed'], '/', len(poses), flush=True)
    print('ERRORS:', len(errors), flush=True)
    print('REVIEW_POSES:', review_count, flush=True)
    print('LIGAND_ASSIGNMENT: NOT_YET_DETERMINED', flush=True)
    return 0 if not errors and not changed else 2


def main():
    """점검 범위와 파일 크기 상한을 지정합니다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection-run', type=Path, default=DEFAULT_SELECTION)
    parser.add_argument('--max-input-mib', type=int, default=128)
    parser.add_argument('--max-atoms', type=int, default=250000)
    args = parser.parse_args()
    if args.max_input_mib < 1 or args.max_atoms < 1:
        parser.error('크기 상한은 양수여야 합니다.')
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
