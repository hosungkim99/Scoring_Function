#!/usr/bin/env python3
"""경로 보안과 파일 입출력 — 공통 모듈.

출력 경로가 허용된 사용자 폴더 안인지 확인하는 것과, 표·JSON·바이트를
읽고 쓰는 것. 파이프라인 전체가 같은 함수를 씁니다 — read_bytes 는 41개
파일에서 82번, write_json 은 43개 파일에서 112번 불립니다.

이 파일의 함수와 상수는 원래 파이프라인 스크립트 안에 있던 것을 **소스 줄 그대로**
옮긴 것입니다. 한 글자도 다시 쓰지 않았습니다. 원래 자리에는 같은 이름의 호환
별칭이 남아 있어 부르는 쪽 코드는 바뀌지 않았습니다.

옮겨온 곳:
    ALLOWED_ROOT           <- 03_select_representative_systems.py
    checked_path           <- 03_select_representative_systems.py
    safe_mkdir             <- 03_select_representative_systems.py
    write_json             <- 03_select_representative_systems.py
    write_csv              <- 03_select_representative_systems.py
    fingerprint            <- 03_select_representative_systems.py
    encoded                <- 04_audit_selected_structures.py
    read_bytes             <- 05_audit_input_roles.py
    j                      <- 05_audit_input_roles.py
    save_csv               <- 04_audit_selected_structures.py

common 은 파이프라인 스크립트를 부르지 않습니다(순환 방지).
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import types


# 작업 루트. 쓰기는 전부 이 아래에서만 일어납니다.
# 기본은 이 저장소의 부모 폴더이며, 다른 자리에서는 SCORING_FUNCTION_ROOT 로 재정의합니다.
# (03번에 있던 주석을 ALLOWED_ROOT 와 함께 옮겼습니다.)
ALLOWED_ROOT = Path(os.environ.get(
    'SCORING_FUNCTION_ROOT', str(Path(__file__).resolve().parents[4])))

def checked_path(path):
    """출력 경로가 사용자 폴더 안에 있고 심볼릭 링크가 없는지 확인합니다."""
    if not ALLOWED_ROOT.is_dir() or ALLOWED_ROOT.resolve() != ALLOWED_ROOT:
        raise RuntimeError('허용된 사용자 경로가 없거나 실제 경로가 다릅니다.')
    path = Path(os.path.abspath(path))
    path.relative_to(ALLOWED_ROOT)
    path.resolve(strict=False).relative_to(ALLOWED_ROOT)
    current = ALLOWED_ROOT
    for part in path.relative_to(ALLOWED_ROOT).parts:
        current = current / part
        if current.is_symlink():
            raise RuntimeError(f'출력 경로에 심볼릭 링크가 있습니다: {current}')
    return path


def safe_mkdir(path):
    """출력 디렉터리를 허용된 범위에만 만듭니다."""
    path = checked_path(path)
    current = ALLOWED_ROOT
    for part in path.relative_to(ALLOWED_ROOT).parts:
        current = checked_path(current / part)
        if not current.exists():
            current.mkdir()
        if not current.is_dir():
            raise RuntimeError(f'디렉터리가 아닙니다: {current}')
    return path


def write_json(path, data):
    """기존 파일을 덮어쓰지 않고 JSON을 저장합니다."""
    with checked_path(path).open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def write_csv(path, rows):
    """표를 UTF-8 CSV로 저장합니다."""
    if not rows:
        raise ValueError('저장할 표가 비어 있습니다.')
    with checked_path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    """입력 파일의 경로·크기·수정 시각·해시를 기록합니다."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        before = os.fstat(handle.fileno())
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f'읽는 동안 입력이 변경됐습니다: {path}')
    return {'path': str(path), 'size_bytes': after.st_size,
            'mtime_ns': after.st_mtime_ns, 'sha256': digest.hexdigest()}


def encoded(value):
    """복합 정보를 CSV의 JSON 문자열 열로 저장합니다."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def read_bytes(path, limit):
    """상한 이하의 파일만 읽고 읽는 동안 변경되지 않았는지 확인합니다."""
    with Path(path).open('rb') as handle:
        before = os.fstat(handle.fileno())
        if before.st_size > limit:
            raise ValueError(f'읽기 크기 상한 초과: {path}')
        raw = handle.read(limit + 1)
        after = os.fstat(handle.fileno())
    if len(raw) > limit or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'읽는 동안 파일 변경 또는 크기 상한 초과: {path}')
    return raw, {'path': str(path), 'size_bytes': after.st_size,
                 'mtime_ns': after.st_mtime_ns, 'sha256': hashlib.sha256(raw).hexdigest()}


def j(value):
    """복합 값을 CSV 안에 저장하기 위해 JSON 문자열로 변환합니다."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def save_csv(path, data, empty_fields):
    """오류 행에서 일부 열이 없더라도 공통 헤더를 만들어 저장합니다."""
    fields = list(dict.fromkeys(key for row in data for key in row)) or list(empty_fields)
    with helper.checked_path(path).open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


# 04번의 save_csv 는 helper.checked_path 를 부릅니다. helper 는 곧 03번이고,
# 03번의 checked_path 가 바로 위에 있는 그 함수입니다.
helper = types.SimpleNamespace(checked_path=checked_path)
