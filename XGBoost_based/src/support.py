#!/usr/bin/env python3
"""출처 지문 — 이 실행에 코드를 보탠 파일들의 SHA-256.

결과 JSON 의 `support_sha256` 은 "이 숫자를 만든 코드가 정확히 무엇이었나" 를 남깁니다.
예전에는 스크립트마다 앞 번호의 경로 상수를 손으로 이어 적었습니다:

    'support_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (_union_path, union._combination_path,
                                 combination._selection_path, selection._combined_path,
                                 combined._graded_path, graded._ranking_path,
                                 ranking._baseline_path, baseline._support_path,
                                 roles._support_path, audit._support_path)}

이 목록 자체가 28 -> 45 사슬을 유지해야 하는 이유 중 하나였습니다. 그리고 손으로 적는
한 빠뜨리기 쉽습니다. 여기서는 **실제로 불러온 모듈을 그대로 읽어** 목록을 만듭니다.
빠뜨릴 수가 없고, 사슬도 필요 없습니다.
"""
import hashlib
import sys
from pathlib import Path

# load_common / load_src 가 sys.modules 에 등록할 때 쓰는 접두사.
_PREFIXES = ('scoring_common_', 'scoring_src_')


def contributors(extra=()):
    """이 실행에 코드를 보탠 파일 목록. 부른 스크립트 자신은 extra 로 넘깁니다."""
    found = {}
    for name, mod in list(sys.modules.items()):
        if not name.startswith(_PREFIXES):
            continue
        f = getattr(mod, '__file__', None)
        if f:
            p = Path(f).resolve()
            found[p] = None
    # 사슬로 불러온 단계 스크립트(아직 남아 있는 것)도 함께 셉니다.
    for name, mod in list(sys.modules.items()):
        if name.endswith('_support') or name == 'pipeline_paths':
            f = getattr(mod, '__file__', None)
            if f:
                found[Path(f).resolve()] = None
    for e in extra:
        if e:
            found[Path(e).resolve()] = None
    return sorted(found)


def sha256_map(extra=()):
    """{파일이름: sha256} 를 돌려줍니다. 결과 JSON 에 그대로 넣습니다."""
    out = {}
    for p in contributors(extra):
        try:
            out[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
    return out
