#!/usr/bin/env python3
"""공통 함수를 common/ 으로 옮기고 원래 자리에 호환 별칭을 남깁니다 (Phase 3).

**한 글자도 바꾸지 않는다** 가 이 도구의 유일한 설계 목표입니다. 함수 본문을 다시
쓰지 않고 소스 줄을 그대로 잘라 옮깁니다. 그래서 회귀 지문의 AST 해시가 움직이지
않고, "로직 불변" 을 함수 단위로 증명할 수 있습니다.

**원래 모듈 이름으로 부르던 자리를 어떻게 하나**

    옮기는 함수 중 몇 개는 `helper.checked_path` · `audit.rows` · `roles.read_bytes`
    · `combined.rule_order` 처럼 **다른 스크립트 모듈을 통해** 부릅니다. 본문을
    `_io.read_bytes` 로 고치면 AST 가 바뀌어 불변을 증명할 수 없습니다.

    그래서 common 안에 같은 이름의 SimpleNamespace 를 두고 필요한 속성만 묶습니다.
    본문은 그대로 `roles.read_bytes(...)` 를 부르고, 그 `roles` 가 common 안의
    묶음을 가리킵니다. 가리키는 함수는 **지금과 똑같은 코드**입니다.

**왜 순환이 없나**

    common/io.py 는 아무것도 부르지 않습니다. common/structure.py 는 io.py 만
    부릅니다. common/evaluate.py 는 아무것도 부르지 않습니다. common 은 파이프라인
    스크립트를 절대 부르지 않습니다 — 그래서 03 이 io.py 를 써도 순환이 생기지 않습니다.

**옮기지 않은 것과 이유** (문서에 남길 목록)

    checked_path    01·02·03 에 코드가 서로 다릅니다. 03 것만 옮기고 01·02 는 그대로.
    safe_mkdir      02 와 03 의 본문은 같지만 그 안의 checked_path 가 서로 다른 함수로
                    풀립니다. 본문이 같아도 부르는 대상이 달라 02 는 건드리지 않습니다.
    write_json      02·03 의 시그니처가 다릅니다((path, value) vs (path, data)).
    random_topk     기본값이 TOPK 에 묶여 있고 TOPK 가 프로젝트 안에서 세 값입니다
                    (09·10·24·25·28 은 5, 39·40·45 는 (1,3,5), 29·30 은 28 의 별칭).
    make_xgb        graded.TOPK(30번 모듈)를 씁니다. common 이 30 을 부르면
                    30 -> 29 -> 28 -> 05 -> 04 -> 03 -> common/io 로 순환이 됩니다.
                    외부 사용도 없습니다(40번 자기 fit_predict 만 씁니다).
    random_topk_success  09 = 24, 10 = 25 로 같은 코드가 두 쌍입니다. 어느 쪽도
                    '정답' 이 아니어서 common 에 두 이름을 만들지 않았습니다.
    build_ranker / relevance_from_sc   29·30 과 30·31 의 코드가 다릅니다.

사용법
    python pipeline/99_tools/extract_common.py --dry-run
    python pipeline/99_tools/extract_common.py --apply
"""
import argparse
import ast
import difflib
import importlib.util
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

TOOL_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = TOOL_DIR.parent
COMMON_DIR = PIPELINE_DIR / 'common'

_spec = importlib.util.spec_from_file_location('pipeline_paths', COMMON_DIR / 'paths.py')
paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paths)

# (원본 파일, 종류, 이름) — 종류는 'func' 또는 'const'. 순서가 common 모듈의 기록 순서입니다.
PLAN = {
    'io': {
        'title': '경로 보안과 파일 입출력',
        'why': ('출력 경로가 허용된 사용자 폴더 안인지 확인하는 것과, 표·JSON·바이트를\n'
                '읽고 쓰는 것. 파이프라인 전체가 같은 함수를 씁니다 — read_bytes 는 41개\n'
                '파일에서 82번, write_json 은 43개 파일에서 112번 불립니다.'),
        'imports': ['import csv', 'import hashlib', 'import json', 'import os',
                    'from pathlib import Path', 'import types'],
        'items': [
            ('03_select_representative_systems.py', 'const', 'ALLOWED_ROOT'),
            ('03_select_representative_systems.py', 'func', 'checked_path'),
            ('03_select_representative_systems.py', 'func', 'safe_mkdir'),
            ('03_select_representative_systems.py', 'func', 'write_json'),
            ('03_select_representative_systems.py', 'func', 'write_csv'),
            ('03_select_representative_systems.py', 'func', 'fingerprint'),
            ('04_audit_selected_structures.py', 'func', 'encoded'),
            ('05_audit_input_roles.py', 'func', 'read_bytes'),
            ('05_audit_input_roles.py', 'func', 'j'),
            ('04_audit_selected_structures.py', 'func', 'save_csv'),
        ],
        'shims': [('helper', ['checked_path'],
                   '04번의 save_csv 는 helper.checked_path 를 부릅니다. helper 는 곧 03번이고,\n'
                   '03번의 checked_path 가 바로 위에 있는 그 함수입니다.')],
        'from_io': [],
    },
    'structure': {
        'title': 'CIF 읽기와 원자 행·좌표',
        'why': ('CIF 를 좌표·식별자를 바꾸지 않고 읽어 범주 행과 원자 표를 돌려주는 것,\n'
                '그리고 행 번호로 중원자 좌표와 잔기 키를 뽑는 것. 04·07 에 흩어져 있었고\n'
                'read_atoms 는 11개 파일, pick_coords 는 9개 파일이 씁니다.'),
        'imports': ['from collections import Counter, defaultdict', 'import hashlib',
                    'import importlib.util', 'import json', 'import math', 'import os',
                    'from pathlib import Path', 'import sys', 'import types',
                    'import gemmi', 'import numpy as np'],
        'items': [
            ('04_audit_selected_structures.py', 'const', 'RESIDUE_FIELDS'),
            ('04_audit_selected_structures.py', 'const', 'WATER_NAMES'),
            ('07_contact_features.py', 'const', 'MAX_ATOMS'),
            ('04_audit_selected_structures.py', 'func', 'clean'),
            ('04_audit_selected_structures.py', 'func', 'rows'),
            ('04_audit_selected_structures.py', 'func', 'entity_kind'),
            ('04_audit_selected_structures.py', 'func', 'finite_number'),
            ('04_audit_selected_structures.py', 'func', 'inspect_cif'),
            ('07_contact_features.py', 'func', 'load_atom_sets'),
            ('07_contact_features.py', 'func', 'read_atoms'),
            ('07_contact_features.py', 'func', 'pick_coords'),
        ],
        'shims': [('audit', ['rows', 'RESIDUE_FIELDS', 'finite_number'],
                   '07번의 read_atoms·pick_coords 는 audit.rows·audit.RESIDUE_FIELDS·\n'
                   'audit.finite_number 를 부릅니다. audit 는 곧 04번이고, 그 셋이 위에 있습니다.'),
                  ('roles', ['read_bytes'],
                   '07번의 read_atoms 는 roles.read_bytes 를 부릅니다. roles 는 곧 05번이고,\n'
                   '05번의 read_bytes 는 common/io.py 로 옮겼습니다.')],
        'from_io': ['encoded', 'read_bytes'],
    },
    'evaluate': {
        'title': '평가 규칙과 통계',
        'why': ('동점 처리, 선택 규칙의 순서, 성공 여부, lift, 짝지은 비교의 표준오차.\n'
                '28·31·32·39 에 흩어져 있었고 판정의 분모가 되는 수를 내는 자리입니다.'),
        'imports': ['import hashlib', 'import math', 'import types'],
        'items': [
            ('31_combined_model.py', 'const', 'RULE_B_MAX'),
            ('31_combined_model.py', 'const', 'RULES'),
            ('32_feature_selection.py', 'const', 'HEADLINE_RULE'),
            ('28_baseline_model.py', 'func', 'tie_key'),
            ('28_baseline_model.py', 'func', 'normalized_lift'),
            ('31_combined_model.py', 'func', 'rule_order'),
            ('32_feature_selection.py', 'func', 'hits_from_order'),
            ('39_baseline_contrast.py', 'func', 'mean_se'),
            ('39_baseline_contrast.py', 'func', 'mcnemar_exact'),
            ('39_baseline_contrast.py', 'func', 'rate_block'),
        ],
        'shims': [('combined', ['rule_order'],
                   '32번의 hits_from_order 는 combined.rule_order 를 부릅니다. combined 는\n'
                   '곧 31번이고, 31번의 rule_order 가 위에 있습니다.')],
        'from_io': [],
    },
}

# 원본 파일 -> {공통모듈: [남길 별칭 이름들]}
ALIASES = {
    '03_select_representative_systems.py': {
        'io': ['ALLOWED_ROOT', 'checked_path', 'safe_mkdir', 'write_json', 'write_csv',
               'fingerprint']},
    '04_audit_selected_structures.py': {
        'io': ['encoded', 'save_csv'],
        'structure': ['RESIDUE_FIELDS', 'WATER_NAMES', 'clean', 'rows', 'entity_kind',
                      'finite_number', 'inspect_cif']},
    '05_audit_input_roles.py': {'io': ['read_bytes', 'j']},
    '07_contact_features.py': {
        'structure': ['MAX_ATOMS', 'load_atom_sets', 'read_atoms', 'pick_coords']},
    '10_label_stratified.py': {'evaluate': ['tie_key']},
    '25_evaluate.py': {'evaluate': ['tie_key']},
    '28_baseline_model.py': {'evaluate': ['tie_key', 'normalized_lift']},
    '31_combined_model.py': {'evaluate': ['RULE_B_MAX', 'RULES', 'rule_order']},
    '32_feature_selection.py': {'evaluate': ['HEADLINE_RULE', 'hits_from_order']},
    '39_baseline_contrast.py': {'evaluate': ['mean_se', 'mcnemar_exact', 'rate_block']},
}

BOOTSTRAP = """# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('common/paths.py 를 찾지 못했습니다. pipeline/ 안에서 실행해야 합니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)"""


def source_of(path, kind, name):
    """항목의 소스 줄을 그대로 돌려줍니다. (시작줄, 끝줄, 텍스트) 모두 1-based."""
    lines = path.read_text(encoding='utf-8').splitlines()
    tree = ast.parse('\n'.join(lines))
    for node in tree.body:
        if kind == 'func' and isinstance(node, ast.FunctionDef) and node.name == name:
            if node.decorator_list:
                raise SystemExit('데코레이터가 있는 함수는 다루지 않습니다: ' + name)
            return node.lineno, node.end_lineno, lines[node.lineno - 1:node.end_lineno]
        if kind == 'const' and isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return node.lineno, node.end_lineno, lines[node.lineno - 1:node.end_lineno]
    raise SystemExit(f'{path.name} 에서 {kind} {name} 을 찾지 못했습니다.')


def build_common(mod, spec):
    """공통 모듈 한 개의 본문을 만듭니다. 옮긴 코드는 자른 줄 그대로입니다."""
    out = ['#!/usr/bin/env python3', '"""' + spec['title'] + ' — 공통 모듈.', '']
    for line in spec['why'].splitlines():
        out.append(line)
    out += ['',
            '이 파일의 함수와 상수는 원래 파이프라인 스크립트 안에 있던 것을 **소스 줄 그대로**',
            '옮긴 것입니다. 한 글자도 다시 쓰지 않았습니다. 원래 자리에는 같은 이름의 호환',
            '별칭이 남아 있어 부르는 쪽 코드는 바뀌지 않았습니다.', '', '옮겨온 곳:']
    seen = []
    for src, kind, name in spec['items']:
        tag = f'    {name:22s} <- {src}'
        if tag not in seen:
            out.append(tag)
            seen.append(tag)
    out += ['', 'common 은 파이프라인 스크립트를 부르지 않습니다(순환 방지).', '"""']
    for imp in spec['imports']:
        out.append(imp)
    out.append('')
    if spec['from_io']:
        out += ['# common/io.py 는 같은 폴더의 형제입니다. 옮겨온 본문이 쓰는 이름을 맞춰 둡니다.',
                '# paths.load_common 과 같은 이름으로 sys.modules 에 등록해, 한 프로세스에 io 가 한 벌만',
                '# 되게 합니다(사슬 어디서 불러도 같은 함수 객체입니다).',
                "_io_key = 'scoring_common_io'",
                'if _io_key in sys.modules:',
                '    _io = sys.modules[_io_key]',
                'else:',
                "    _io_spec = importlib.util.spec_from_file_location("
                "_io_key, Path(__file__).with_name('io.py'))",
                '    _io = importlib.util.module_from_spec(_io_spec)',
                '    sys.modules[_io_key] = _io',
                '    _io_spec.loader.exec_module(_io)']
        for n in spec['from_io']:
            out.append(f'{n} = _io.{n}')
        out.append('')
    out.append('')
    for src, kind, name in spec['items']:
        p = paths.locate(src)
        _s, _e, text = source_of(p, kind, name)
        out.extend(text)
        out.append('')
        if kind == 'func':
            out.append('')
    for shim_name, attrs, why in spec['shims']:
        out.append('# ' + why.replace('\n', '\n# '))
        args = ', '.join(f'{a}={a}' for a in attrs)
        out.append(f'{shim_name} = types.SimpleNamespace({args})')
        out.append('')
    while out and out[-1] == '':
        out.pop()
    return '\n'.join(out) + '\n'


def ensure_importlib(lines):
    """importlib.util 임포트가 없으면 마지막 최상위 import 뒤에 넣습니다."""
    if any(re.match(r'^import importlib\.util\s*$', l) for l in lines):
        return lines, False
    last = None
    for i, l in enumerate(lines[:80]):
        if re.match(r'^(import |from )\S', l):
            last = i
    if last is None:
        raise SystemExit('임포트 블록을 찾지 못했습니다.')
    return lines[:last + 1] + ['import importlib.util'] + lines[last + 1:], True


def rewrite_origin(name, groups):
    """원본에서 옮긴 항목을 지우고 그 자리에 로더와 호환 별칭을 넣습니다."""
    p = paths.locate(name)
    original = p.read_text(encoding='utf-8')
    lines = original.splitlines()

    # 지울 줄 범위를 모읍니다 (1-based, 양끝 포함).
    ranges = []
    for mod, names in groups.items():
        for item in names:
            kind = 'const' if item.isupper() else 'func'
            s, e, _t = source_of(p, kind, item)
            ranges.append((s, e))
    ranges.sort()
    first = ranges[0][0]
    drop = set()
    for s, e in ranges:
        drop.update(range(s, e + 1))

    block = ['# ---- 공통 모듈에서 가져옵니다 (Phase 3) ----',
             '# 아래 이름들은 원래 이 파일에 있던 코드입니다. common/ 으로 옮기고 호환을 위해',
             '# 같은 이름을 남깁니다. 부르는 쪽 코드는 바뀌지 않았습니다.']
    for mod in sorted(groups):
        block.append(f"_{mod} = _paths.load_common('{mod}')")
        for item in groups[mod]:
            block.append(f'{item} = _{mod}.{item}')
    block.append('# ---- 여기까지 ----')

    new = []
    inserted = False
    for i, line in enumerate(lines, start=1):
        if i in drop:
            if not inserted and i == first:
                new.extend(block)
                inserted = True
            continue
        new.append(line)

    # 부트스트랩이 없으면(01·02·03 같은 사슬 머리) 별칭 블록 앞에 넣습니다.
    text = '\n'.join(new)
    added_import = False
    if '_paths_spec' not in text:
        new, added_import = ensure_importlib(new)
        at = new.index('# ---- 공통 모듈에서 가져옵니다 (Phase 3) ----')
        new = new[:at] + BOOTSTRAP.splitlines() + [''] + new[at:]
        text = '\n'.join(new)

    text = re.sub(r'\n{4,}', '\n\n\n', text)
    if not text.endswith('\n'):
        text += '\n'
    return original, text, added_import


def main():
    """공통 모듈을 만들고 원본에 호환 별칭을 남깁니다."""
    ap = argparse.ArgumentParser(description='공통 함수를 common/ 으로 옮깁니다.')
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only', default=None, help='원본 파일 하나만 diff 로 봅니다')
    args = ap.parse_args()
    if args.apply == args.dry_run:
        ap.error('--apply 또는 --dry-run 중 하나만 쓰세요.')

    made = {}
    for mod, spec in PLAN.items():
        made[mod] = build_common(mod, spec)
        print(f'common/{mod}.py  {len(made[mod].splitlines()):4d}줄  '
              f'항목 {len(spec["items"])}  shim {len(spec["shims"])}')

    if args.apply:
        for mod, text in made.items():
            (COMMON_DIR / (mod + '.py')).write_text(text, encoding='utf-8', newline='\n')

    print()
    targets = ALIASES if not args.only else {args.only: ALIASES[args.only]}
    for name, groups in targets.items():
        original, text, added = rewrite_origin(name, groups)
        n = sum(len(v) for v in groups.values())
        print(f'{name:38s} 별칭 {n:2d}개  모듈 {sorted(groups)}'
              + ('  + importlib.util 임포트' if added else ''))
        if args.dry_run and args.only:
            for d in difflib.unified_diff(original.splitlines(), text.splitlines(),
                                          fromfile=name + ' (전)', tofile=name + ' (후)',
                                          lineterm='', n=2):
                print(d)
        if args.apply:
            paths.locate(name).write_text(text, encoding='utf-8', newline='\n')

    print()
    print('적용됨' if args.apply else '시험 실행(파일은 그대로)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
