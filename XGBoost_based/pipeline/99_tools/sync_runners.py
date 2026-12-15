#!/usr/bin/env python3
"""러너 .sh 의 경로 참조를 경로 등록표에서 다시 씁니다. 손으로 고치지 않습니다.

폴더를 옮기면 러너가 가리키는 곳이 전부 틀어집니다. 러너 53개를 손으로 고치면
반드시 몇 개를 빠뜨리므로, common/paths.py 의 REGISTRY 를 읽어 기계가 씁니다.
등록표를 갱신한 뒤 이 도구를 돌리는 것이 폴더 이동의 유일한 절차입니다.

**고치는 것 네 가지뿐입니다**

    1 script_path=   "$project_dir/pipeline/<등록표 경로>" 로 맞춥니다
    2 구체 경로      pipeline/..../NN_x.py · NN_x.sh -> pipeline/<등록표 경로>
                     주석의 sbatch 사용법도 같은 규칙으로 바뀝니다
    3 의존 목록      pipeline/$VAR 를 먹이는 for 루프의 항목을 파일 이름에서
                     등록표 상대 경로로 바꿉니다. 본문의 pipeline/DIR/$VAR 는
                     pipeline/$VAR 로 normalize 합니다
    4 등록표 확인    script_path= 줄 바로 뒤에 common/paths.py 존재 확인을 넣습니다.
                     이제 모든 스크립트가 등록표를 읽으므로, 서버에 common/ 을
                     빠뜨리면 전부 멈춥니다

**건드리지 않는 것 — 지켜야 하는 선**

    #SBATCH 줄       --chdir·--output·--error 는 프로젝트 루트와 logs/ 를 가리키며
                     pipeline/ 을 품지 않습니다. 코드로 막아 둡니다(한 줄이라도
                     바뀌면 예외를 내고 멈춥니다)
    pipeline/ 이 없는 줄   한 글자도 읽지 않습니다
    pipeline/ 과 무관한 for 루프   40번의 `for name in 37_run_freeze_v2 ...` 는
                     out/models/$name 을 봅니다. 본문에 pipeline/$VAR 가 있는
                     루프만 고칩니다
    줄 전체를 다시 쓰지 않습니다   일치한 부분 문자열만 바꿉니다. 다만 의존 목록은
                     지시대로 등록표에서 '생성' 하므로 그 목록만 다시 흘립니다

사용법
    python pipeline/99_tools/sync_runners.py --dry-run
    python pipeline/99_tools/sync_runners.py --dry-run --only 40_run_ladder.sh
    python pipeline/99_tools/sync_runners.py --apply

두 번 돌려도 결과가 같습니다(등록표에서 매번 다시 만들기 때문입니다).
"""
import argparse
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

_spec = importlib.util.spec_from_file_location('pipeline_paths', PIPELINE_DIR / 'common' / 'paths.py')
paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paths)

# pipeline/ 뒤에 폴더가 몇 겹 오든, 끝이 번호 붙은 .py 또는 .sh 인 구체 경로.
CONCRETE = re.compile(r'pipeline/(?:[A-Za-z0-9_.]+/)*(\d\d_[A-Za-z0-9_]+\.(?:py|sh))')
# pipeline/ 뒤에 폴더가 오고 그 다음이 셸 변수인 간접 참조.
INDIRECT_DIR = re.compile(r'pipeline/(?:[A-Za-z0-9_.]+/)+(\$\{?\w+\}?)')
FOR_HEAD = re.compile(r'^(\s*)for (\w+) in (.*)$')
REGISTRY_CHECK_MARK = 'pipeline/common/paths.py'
MAX_COL = 100


def rel_for(basename):
    """파일 이름을 등록표의 pipeline/ 기준 상대 경로로 바꿉니다. 모르면 None."""
    if basename.endswith('.py'):
        if basename in paths.REGISTRY:
            return paths.relative(basename)
        return None
    try:
        return paths.runner_relative(basename)
    except KeyError:
        return None


def runner_files():
    found = {}
    for p in PIPELINE_DIR.rglob('[0-9][0-9]_*.sh'):
        if '__pycache__' in p.parts:
            continue
        found[p.name] = p
    return dict(sorted(found.items()))


def rewrite_concrete(line, unknown):
    """구체 경로를 등록표 경로로 바꿉니다. 일치한 부분만 바꿉니다."""
    def sub(m):
        base = m.group(1)
        rel = rel_for(base)
        if rel is None:
            unknown.add(base)
            return m.group(0)
        return 'pipeline/' + rel
    return CONCRETE.sub(sub, line)


def find_loop(lines, i):
    """lines[i] 가 for 머리면 (머리끝 index, done index, 변수명, 들여쓰기, 항목들)."""
    m = FOR_HEAD.match(lines[i])
    if m is None:
        return None
    indent, var, rest = m.group(1), m.group(2), m.group(3)
    head_end = i
    parts = [rest]
    while parts[-1].rstrip().endswith('\\'):
        head_end += 1
        if head_end >= len(lines):
            return None
        parts.append(lines[head_end])
    head = ' '.join(p.rstrip().rstrip('\\').strip() for p in parts)
    if '; do' not in head and ';do' not in head:
        return None
    items = head.split(';')[0].strip().split()
    done = None
    for j in range(head_end + 1, len(lines)):
        if lines[j].strip() == 'done':
            done = j
            break
        if FOR_HEAD.match(lines[j]):
            return None             # 중첩 루프는 건드리지 않습니다
    if done is None:
        return None
    return head_end, done, var, indent, items


def flow_items(indent, var, items):
    """의존 목록을 등록표 경로로 다시 흘립니다. 이어지는 줄은 원래처럼 정렬합니다."""
    prefix = indent + 'for ' + var + ' in '
    cont = ' ' * len(prefix)
    out, cur = [], prefix
    for k, it in enumerate(items):
        last = k == len(items) - 1
        piece = it + ('; do' if last else '')
        if cur.strip() and len(cur) + len(piece) + 2 > MAX_COL:
            out.append(cur.rstrip() + ' \\')
            cur = cont
        cur += piece + ('' if last else ' ')
    out.append(cur.rstrip())
    return out


def process(path, unknown):
    """러너 하나를 고쳐 새 본문을 돌려줍니다. 원본은 건드리지 않습니다."""
    original = path.read_text(encoding='utf-8')
    lines = original.splitlines()
    sbatch_before = [l for l in lines if l.startswith('#SBATCH')]
    out = []
    i = 0
    notes = []
    while i < len(lines):
        line = lines[i]

        # #SBATCH 줄은 읽지도 바꾸지도 않습니다.
        if line.startswith('#SBATCH'):
            out.append(line)
            i += 1
            continue

        loop = find_loop(lines, i)
        if loop is not None:
            head_end, done, var, indent, items = loop
            body = lines[head_end + 1:done]
            feeds = any(re.search(r'pipeline/(?:[A-Za-z0-9_.]+/)*\$\{?' + var + r'\}?', b)
                        for b in body)
            if feeds:
                new_items = []
                for it in items:
                    rel = rel_for(it)
                    new_items.append(rel if rel is not None else it)
                out.extend(flow_items(indent, var, new_items))
                for b in body:
                    out.append(INDIRECT_DIR.sub(lambda m: 'pipeline/' + m.group(1), b))
                out.append(lines[done])
                notes.append(f'의존 목록 {len(items)}개 재생성 (for {var})')
                i = done + 1
                continue
            # pipeline/ 과 무관한 루프 — 한 글자도 안 바꿉니다.
            out.extend(lines[i:done + 1])
            i = done + 1
            continue

        if 'pipeline/' in line:
            new = rewrite_concrete(line, unknown)
            new = INDIRECT_DIR.sub(lambda m: 'pipeline/' + m.group(1), new)
            out.append(new)
            if new != line and line.lstrip().startswith('script_path='):
                notes.append('script_path 갱신')
        else:
            out.append(line)

        # script_path= 줄 바로 뒤에 등록표 확인을 넣습니다(없을 때만).
        if line.startswith('script_path=') and REGISTRY_CHECK_MARK not in original:
            out.append("# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.")
            out.append("# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.")
            out.append('paths_registry="$project_dir/pipeline/common/paths.py"')
            out.append('[[ -r "$paths_registry" ]] || {')
            out.append("    printf '%s\\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }")
            notes.append('등록표 확인 삽입')
        i += 1

    new_text = '\n'.join(out) + ('\n' if original.endswith('\n') else '')

    # 지켜야 하는 선: #SBATCH 줄이 하나라도 바뀌면 멈춥니다.
    sbatch_after = [l for l in new_text.splitlines() if l.startswith('#SBATCH')]
    if sbatch_before != sbatch_after:
        raise RuntimeError('#SBATCH 줄이 바뀌었습니다: ' + path.name)
    return original, new_text, notes


def main():
    """러너의 경로 참조를 등록표에서 다시 씁니다."""
    ap = argparse.ArgumentParser(description='러너 .sh 의 경로를 경로 등록표에서 다시 씁니다.')
    ap.add_argument('--apply', action='store_true', help='파일에 실제로 씁니다')
    ap.add_argument('--dry-run', action='store_true', help='고칠 내용을 diff 로만 보여줍니다')
    ap.add_argument('--only', default=None, help='러너 하나만 (예: 40_run_ladder.sh)')
    args = ap.parse_args()
    if args.apply == args.dry_run:
        ap.error('--apply 또는 --dry-run 중 하나만 쓰세요.')

    files = runner_files()
    if args.only:
        if args.only not in files:
            ap.error('그런 러너가 없습니다: ' + args.only)
        files = {args.only: files[args.only]}

    unknown = set()
    changed = 0
    for name, path in files.items():
        original, new_text, notes = process(path, unknown)
        if original == new_text:
            continue
        changed += 1
        if args.dry_run:
            print('=' * 70)
            print(name, '·', ' / '.join(notes) if notes else '경로 치환')
            print('=' * 70)
            for d in difflib.unified_diff(original.splitlines(), new_text.splitlines(),
                                          fromfile=name + ' (전)', tofile=name + ' (후)',
                                          lineterm='', n=2):
                print(d)
            print()
        else:
            # Path.write_text 의 newline= 은 3.10 부터이므로 쓰지 않습니다(이 환경은 3.9).
            # 줄바꿈은 LF 로 고정합니다 — 러너는 서버에서 bash 가 읽습니다.
            with open(path, 'w', encoding='utf-8', newline='\n') as fh:
                fh.write(new_text)

    print(f'대상 {len(files)} · 바뀔(바뀐) 러너 {changed}')
    if unknown:
        print('등록표에 없어 그대로 둔 이름:', ', '.join(sorted(unknown)))
    print('적용됨' if args.apply else '시험 실행(파일은 그대로)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
