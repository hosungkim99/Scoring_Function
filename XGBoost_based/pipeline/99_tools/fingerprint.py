#!/usr/bin/env python3
"""회귀 지문 도구. 폴더 정리가 로직을 바꾸지 않았음을 함수 단위로 증명합니다.

지문 네 가지를 떠서 Phase 사이에 비교합니다 — 파일 AST 지문, import 이름공간 지문,
argparse CLI 표면, 러너 문법 검사. 파일을 폴더 키가 아니라 **파일 이름**으로 키잡기
때문에 폴더 이동(Phase 2)과 공통 함수 추출(Phase 3) 양쪽에 그대로 쓸 수 있습니다.

왜 이 도구가 필요한가
    지시문의 회귀 셋(40번 칸7 +0.0494 · 39번 B1 +0.0382 · 44번 후보 67)은 로컬에서
    실행도 대조도 안 됩니다. xgboost 가 없고, 기준이 되는 out/models·out/contrast·
    out/feature_matrix_all/44_run_integrate_v2_v2 가 로컬에 없고, 44번 입력인
    out/consensus·out/validity 도 없습니다. 그래서 "같은 숫자가 나온다"를 대신해
    "함수 본문과 상수가 한 글자도 안 바뀌었다"를 증명합니다.

    숫자 회귀는 Phase 5 서버 반영 때로 남습니다. 이 도구를 서버에도 올려 같은 지문을
    뜨면, 올라간 트리가 로컬에서 검증한 트리와 같은지도 확인할 수 있습니다.

네 가지가 각각 무엇을 막나
    1 파일 지문      함수 387개의 AST 해시(docstring 제외) + 시그니처 + 상수 547개.
                     docstring 을 빼므로 Phase 4 의 주석 작업은 지문을 움직이지 않습니다.
                     Phase 1(경로 치환)·2(이동)·4(문서)가 로직을 건드렸는지 잡습니다.
    2 이름공간 지문  46 모듈을 실제로 import 해 전이적으로 닿는 함수·상수 전부.
                     Phase 3 에서 함수가 common/ 으로 옮겨가도 같은 이름에 같은 AST 의
                     함수가 닿는지를 보므로 호환 별칭까지 검사합니다.
    3 CLI 표면       --help 출력. 옵션 이름·기본값·도움말이 바뀌면 잡힙니다.
                     46개 전부 main() 에서 argparse 조립 뒤 parse_args() 가 첫 작업이라
                     --help 는 아무 일도 하지 않고 종료합니다(실행 전 정적 확인).
    4 러너 문법      bash -n. 러너 52개의 script_path·의존 목록을 고친 뒤 문법이
                     깨지지 않았는지 봅니다.

사용법
    python pipeline/99_tools/fingerprint.py --phase 0
    python pipeline/99_tools/fingerprint.py --phase 1 --compare 0
    python pipeline/99_tools/fingerprint.py --compare 0 --against 2   (뜨지 않고 비교만)

출력: pipeline/99_tools/fingerprint/phase<N>_{files,namespace,cli,runners,env}.json
      및 phase<N>_sha256.txt
비교 결과는 화면에 찍고, 로직 변화가 하나라도 있으면 종료코드 2 로 끝납니다.
GT·out/·logs/ 를 읽지도 쓰지도 않습니다.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import types

sys.dont_write_bytecode = True
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

TOOL_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = TOOL_DIR.parent
OUT_DIR = TOOL_DIR / 'fingerprint'
SRC_DIR = PIPELINE_DIR.parent / 'src'

# 지문 대상 — 번호 붙은 단계 스크립트, common 모듈, 그리고 src 모듈.
# src/ 는 2026-12 에 생겼습니다. 여러 단계가 함께 쓰던 로직이 번호 스크립트 안에 있어서
# 뒤 번호가 앞 번호를 통째로 불러야만 닿았는데(28 -> 45 로 15단계), 그 공유분을 src/ 로
# 옮겨 사슬을 끊었습니다. **지문이 src/ 를 빠뜨리면 '로직 불변' 증명이 거짓이 됩니다.**
SCRIPT_GLOBS = ('[0-9][0-9]_*.py',)
COMMON_GLOB = 'common/*.py'
SRC_GLOB = '*.py'
RUNNER_GLOBS = ('[0-9][0-9]_*.sh',)

# 환경 기록에 남길 패키지. 없으면 '없음' 으로 적습니다.
PACKAGES = ('numpy', 'pandas', 'pyarrow', 'sklearn', 'scipy', 'rdkit', 'gemmi', 'xgboost')

# 이름공간을 따라 내려갈 최대 깊이. 03~05 창고가 사슬 끝까지 닿는 데 4면 충분합니다.
MAX_DEPTH = 4

# --help 출력이 터미널 너비에 따라 줄바꿈이 달라지므로 폭을 고정합니다.
HELP_COLUMNS = '100'
HELP_TIMEOUT = 180


# ---------------------------------------------------------------- 대상 수집

def script_paths():
    """번호 붙은 .py 를 폴더와 무관하게 전부 모읍니다. 키는 파일 이름입니다."""
    found = {}
    for pat in SCRIPT_GLOBS:
        for p in PIPELINE_DIR.rglob(pat):
            if '__pycache__' in p.parts:
                continue
            if p.name in found:
                raise SystemExit(f'파일 이름이 겹칩니다: {p.name}')
            found[p.name] = p
    for p in sorted(PIPELINE_DIR.glob(COMMON_GLOB)):
        if p.name.startswith('__'):
            continue
        found[f'common/{p.name}'] = p
    for p in sorted(SRC_DIR.glob(SRC_GLOB)):
        if p.name.startswith('__'):
            continue
        found[f'src/{p.name}'] = p
    return dict(sorted(found.items()))


def runner_paths():
    """러너 .sh 를 폴더와 무관하게 전부 모읍니다."""
    found = {}
    for pat in RUNNER_GLOBS:
        for p in PIPELINE_DIR.rglob(pat):
            if '__pycache__' in p.parts:
                continue
            found[p.name] = p
    return dict(sorted(found.items()))


def rel(p):
    """pipeline/ 기준 상대 경로. src/ 는 pipeline/ 밖이므로 그 위에서 잽니다."""
    try:
        return p.relative_to(PIPELINE_DIR).as_posix()
    except ValueError:
        return p.relative_to(PIPELINE_DIR.parent).as_posix()


# ---------------------------------------------------------------- AST 지문

def strip_docstring(body):
    """본문 첫 문장이 문자열이면 뺍니다. 주석은 AST 에 아예 없습니다."""
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
       and isinstance(body[0].value.value, str):
        return body[1:]
    return list(body)


def ast_hash(node):
    """함수·클래스 한 개의 본문을 docstring 없이 해시합니다."""
    clone = ast.Module(body=strip_docstring(node.body), type_ignores=[])
    return hashlib.sha256(ast.dump(clone).encode('utf-8')).hexdigest()[:16]


def source_ast_hash(obj):
    """실제로 불러온 함수의 소스를 다시 파싱해 해시합니다(정의 위치와 무관)."""
    import inspect
    try:
        src = inspect.getsource(obj)
    except (OSError, TypeError):
        return '출처없음'
    try:
        node = ast.parse(textwrap_dedent(src)).body[0]
    except SyntaxError:
        return '파싱실패'
    return ast_hash(node)


def textwrap_dedent(src):
    """중첩 함수는 들여쓰기가 남아 있어 그대로 파싱되지 않으므로 벗깁니다."""
    import textwrap
    return textwrap.dedent(src)


# ---------------------------------------------------------------- 1 파일 지문

def file_fingerprint():
    """파일마다 최상위 함수·클래스의 AST 해시와 시그니처, 모듈 수준 대입을 기록합니다.

    모듈 수준 대입은 대문자(상수)와 그 밖(모듈변수)으로 나눠 둘 다 적습니다.
    `_support_path = Path(__file__).with_name('05_audit_input_roles.py')` 처럼
    소문자 대입이 44개 경로 참조 중 38개를 차지하므로, 대문자만 보면 Phase 1 편집의
    대부분을 파일 지문이 못 봅니다.
    """
    out = {}
    for key, p in script_paths().items():
        tree = ast.parse(p.read_text(encoding='utf-8'))
        funcs, classes, consts, mvars = {}, {}, {}, {}
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funcs[n.name] = {'시그니처': ast.unparse(n.args), 'ast': ast_hash(n)}
            elif isinstance(n, ast.ClassDef):
                classes[n.name] = {'ast': ast_hash(n),
                                   '메서드': sorted(c.name for c in n.body
                                                  if isinstance(c, ast.FunctionDef))}
            elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                value = ast.unparse(n.value) if n.value is not None else '(값없음)'
                for tg in targets:
                    if not isinstance(tg, ast.Name):
                        continue
                    (consts if tg.id.isupper() else mvars)[tg.id] = value
        out[key] = {'함수': funcs, '클래스': classes, '상수': consts, '모듈변수': mvars}
    return out


# ---------------------------------------------------------------- 2 이름공간 지문

def walk_namespace(mod, prefix, acc, seen, own, depth):
    """모듈에서 닿는 함수·상수를 전이적으로 모읍니다. 외부 패키지는 건너뜁니다."""
    if depth > MAX_DEPTH:
        return
    for name in dir(mod):
        if name.startswith('__'):
            continue
        try:
            v = getattr(mod, name)
        except Exception:
            continue
        path = f'{prefix}.{name}' if prefix else name
        if isinstance(v, types.FunctionType):
            defined = Path(v.__code__.co_filename).name
            if defined not in own:
                continue            # 외부 패키지 함수는 우리 로직이 아닙니다
            import inspect
            try:
                sig = str(inspect.signature(v))
            except (TypeError, ValueError):
                sig = '시그니처없음'
            acc['함수'][path] = {'시그니처': sig, 'ast': source_ast_hash(v), '정의': defined}
        elif isinstance(v, types.ModuleType):
            f = getattr(v, '__file__', None)
            if f and Path(f).name in own and id(v) not in seen:
                seen.add(id(v))
                walk_namespace(v, path, acc, seen, own, depth + 1)
        elif isinstance(v, (int, float, str, bool, tuple, frozenset, type(None))):
            acc['상수'][path] = repr(v)
        elif isinstance(v, PurePathTypes):
            # 절대 경로는 기계마다 다르므로 프로젝트 아래 상대 경로로 적습니다
            acc['상수'][path] = portable_path(v)
    return


PurePathTypes = (Path, type(Path('.')))


# 저장소를 담고 있는 폴더 이름. 예전에는 계정 이름을 적어 두었는데, 이 저장소는
# 공개되므로 파일에 박지 않고 이 파일의 위치에서 알아냅니다.
# <담은 폴더>/Scoring_Function/XGBoost_based/pipeline/99_tools/<이 파일>
_ENCLOSING = Path(__file__).resolve().parents[4].name


def portable_path(p):
    """경로 상수를 기계 독립적으로 적습니다. 로컬·서버에서 같은 값이 나오게."""
    s = Path(p).as_posix()
    for anchor in ('/Scoring_Function/', '/%s/' % _ENCLOSING):
        if anchor in s:
            return '<루트>' + s.split(anchor, 1)[1]
    return '<절대>' + Path(p).name


def namespace_fingerprint():
    """모듈을 실제로 import 해 전이적으로 닿는 함수·상수를 기록합니다."""
    paths = script_paths()
    own = {p.name for p in paths.values()}
    out = {}
    for key, p in paths.items():
        spec = importlib.util.spec_from_file_location('fp_' + p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:
            out[key] = {'오류': f'{type(exc).__name__}: {exc}'}
            continue
        acc = {'함수': {}, '상수': {}}
        walk_namespace(mod, '', acc, set(), own, 0)
        out[key] = {'함수': dict(sorted(acc['함수'].items())),
                    '상수': dict(sorted(acc['상수'].items()))}
    return out


# ---------------------------------------------------------------- 3 CLI 표면

def cli_fingerprint():
    """--help 출력을 떠서 옵션 표면을 기록합니다. 폭을 고정해 줄바꿈을 안정시킵니다."""
    env = dict(os.environ)
    env['COLUMNS'] = HELP_COLUMNS
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    out = {}
    for key, p in script_paths().items():
        if key.startswith(('common/', 'src/')):
            continue                 # common·src 모듈은 라이브러리라 CLI 가 없습니다
            # --help 를 걸면 argparse 가 없으니 그대로 import 만 되거나, 최상위에서
            # 무거운 패키지를 부르는 파일(src/xgb_fit.py)은 -I 격리 때문에 실패합니다.
            # 둘 다 '코드가 바뀌었나' 와 무관하므로 CLI 표면에서 뺍니다.
            # 이 파일들의 함수·상수는 파일 지문과 이름공간 지문이 그대로 봅니다.
        # -I 는 환경변수를 무시하므로 PYTHONIOENCODING 대신 -X utf8 로 강제합니다.
        # bytes 로 받아 직접 디코딩합니다 — 자식의 한국어 출력이 콘솔 코드페이지로
        # 나와도 출력을 잃지 않게 하기 위함입니다.
        try:
            r = subprocess.run([sys.executable, '-I', '-X', 'utf8', '-B', str(p), '--help'],
                               capture_output=True, env=env,
                               timeout=HELP_TIMEOUT, cwd=str(PIPELINE_DIR))
        except subprocess.TimeoutExpired:
            out[key] = {'상태': '시간초과'}
            continue
        text = (r.stdout or b'').decode('utf-8', errors='replace')
        entry = {'상태': '정상' if r.returncode == 0 else f'종료코드 {r.returncode}',
                 '해시': hashlib.sha256(text.encode('utf-8')).hexdigest()[:16],
                 '옵션': sorted({tok.rstrip(',')
                                for tok in text.replace('\n', ' ').split()
                                if tok.startswith('--')})}
        if r.returncode != 0:
            err = (r.stderr or b'').decode('utf-8', errors='replace')
            entry['오류끝줄'] = err.strip().splitlines()[-1][:200] if err.strip() else ''
        out[key] = entry
    return out


# ---------------------------------------------------------------- 4 러너 문법

def runner_fingerprint():
    """bash -n 으로 러너 문법을 검사하고, 참조하는 경로를 같이 적습니다."""
    bash = shutil.which('bash')
    out = {}
    for key, p in runner_paths().items():
        text = p.read_text(encoding='utf-8', errors='replace')
        refs = sorted({tok.strip('\'"') for line in text.splitlines()
                       for tok in line.split() if 'pipeline/' in tok})
        entry = {'경로': rel(p), '참조': refs}
        if bash is None:
            entry['문법'] = '검사못함(bash 없음)'
        else:
            r = subprocess.run([bash, '-n', str(p)], capture_output=True, text=True)
            entry['문법'] = '정상' if r.returncode == 0 else f'오류: {r.stderr.strip()[:200]}'
        out[key] = entry
    return out


# ---------------------------------------------------------------- 환경·체크섬

def env_fingerprint():
    """파이썬·패키지 버전과 이 도구 자신의 sha256 을 남깁니다."""
    import datetime
    pkgs = {}
    for name in PACKAGES:
        try:
            m = importlib.import_module(name)
            pkgs[name] = getattr(m, '__version__', '버전속성없음')
        except Exception:
            pkgs[name] = '없음'
    return {
        '생성시각': datetime.datetime.now().isoformat(timespec='seconds'),
        '파이썬': sys.version.split()[0],
        '파이썬실행파일': Path(sys.executable).name,
        '플랫폼': platform.platform(),
        '패키지': pkgs,
        'fingerprint.py_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        '대상': {'스크립트': len(script_paths()), '러너': len(runner_paths())},
    }


def sha256_table():
    """지문 대상 전 파일의 체크섬과 현재 경로. 이동·수정 기록용입니다."""
    rows = []
    for key, p in list(script_paths().items()) + list(runner_paths().items()):
        rows.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel(p)}')
    return '\n'.join(sorted(rows)) + '\n'


# ---------------------------------------------------------------- 저장·비교

KINDS = ('files', 'namespace', 'cli', 'runners', 'env')


def path_for(phase, kind, ext='json'):
    return OUT_DIR / f'phase{phase}_{kind}.{ext}'


def take(phase):
    """지문을 떠서 저장합니다. 이미 있으면 덮어쓰지 않고 멈춥니다."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = [path_for(phase, k) for k in KINDS] + [path_for(phase, 'sha256', 'txt')]
    exist = [t for t in targets if t.exists()]
    if exist:
        raise SystemExit('이미 있습니다(덮어쓰지 않습니다): '
                         + ', '.join(t.name for t in exist))
    print(f'phase{phase} 지문을 뜹니다.')
    data = {}
    print('  1/5 파일 지문 ...', end='', flush=True)
    data['files'] = file_fingerprint()
    print(f" 파일 {len(data['files'])}")
    print('  2/5 이름공간 지문 ...', end='', flush=True)
    data['namespace'] = namespace_fingerprint()
    nf = sum(len(v.get('함수', {})) for v in data['namespace'].values())
    print(f' 모듈 {len(data["namespace"])} · 함수 항목 {nf}')
    print('  3/5 CLI 표면 ...', end='', flush=True)
    data['cli'] = cli_fingerprint()
    print(f' 스크립트 {len(data["cli"])}')
    print('  4/5 러너 문법 ...', end='', flush=True)
    data['runners'] = runner_fingerprint()
    print(f' 러너 {len(data["runners"])}')
    print('  5/5 환경 ...', end='', flush=True)
    data['env'] = env_fingerprint()
    print(' 완료')
    for kind in KINDS:
        path_for(phase, kind).write_text(
            json.dumps(data[kind], ensure_ascii=False, sort_keys=True, indent=1) + '\n',
            encoding='utf-8')
    path_for(phase, 'sha256', 'txt').write_text(sha256_table(), encoding='utf-8')
    for kind in KINDS:
        p = path_for(phase, kind)
        print(f'  저장 {p.name}  {p.stat().st_size:,} 바이트')
    p = path_for(phase, 'sha256', 'txt')
    print(f'  저장 {p.name}  {p.stat().st_size:,} 바이트')
    return data


def load(phase, kind):
    p = path_for(phase, kind)
    if not p.exists():
        raise SystemExit(f'{p.name} 이 없습니다.')
    return json.loads(p.read_text(encoding='utf-8'))


def diff_map(old, new, label, lines):
    """두 사전을 비교해 추가·삭제·변경을 lines 에 적고 변경 수를 돌려줍니다."""
    n = 0
    for k in sorted(set(old) - set(new)):
        lines.append(f'  [삭제] {label} {k}')
        n += 1
    for k in sorted(set(new) - set(old)):
        lines.append(f'  [추가] {label} {k}')
        n += 1
    for k in sorted(set(old) & set(new)):
        if old[k] != new[k]:
            lines.append(f'  [변경] {label} {k}')
            lines.append(f'          전: {json.dumps(old[k], ensure_ascii=False)[:160]}')
            lines.append(f'          후: {json.dumps(new[k], ensure_ascii=False)[:160]}')
            n += 1
    return n


def compare(a, b):
    """phase a 와 phase b 를 비교합니다. 로직 변화가 있으면 참을 돌려줍니다."""
    bad = 0
    print(f'\n=== phase{a} 대비 phase{b} ===')

    for kind, inner in (('files', ('함수', '클래스', '상수', '모듈변수')),
                        ('namespace', ('함수', '상수'))):
        old, new = load(a, kind), load(b, kind)
        lines = []
        cnt = 0
        for key in sorted(set(old) | set(new)):
            if key not in old:
                lines.append(f'  [추가] 파일 {key}')
                cnt += 1
                continue
            if key not in new:
                lines.append(f'  [삭제] 파일 {key}')
                cnt += 1
                continue
            o, nw = old[key], new[key]
            if '오류' in o or '오류' in nw:
                if o.get('오류') != nw.get('오류'):
                    lines.append(f'  [오류] {key}: {o.get("오류")} -> {nw.get("오류")}')
                    cnt += 1
                continue
            sub = []
            for field in inner:
                sub_n = diff_map(o.get(field, {}), nw.get(field, {}), field, sub)
                cnt += sub_n
            if sub:
                lines.append(f'  {key}')
                lines.extend('  ' + s for s in sub)
        name = '파일 지문' if kind == 'files' else '이름공간 지문'
        print(f'\n[{name}] 차이 {cnt}건')
        for ln in lines[:200]:
            print(ln)
        if len(lines) > 200:
            print(f'  ... {len(lines) - 200}줄 생략')
        bad += cnt

    # CLI 표면
    old, new = load(a, 'cli'), load(b, 'cli')
    lines = []
    cnt = diff_map(old, new, '스크립트', lines)
    print(f'\n[CLI 표면] 차이 {cnt}건')
    for ln in lines[:80]:
        print(ln)
    bad += cnt

    # 러너 — 경로 참조 변화는 로직이 아니므로 따로 셉니다
    old, new = load(a, 'runners'), load(b, 'runners')
    syn_bad = [k for k, v in new.items() if v.get('문법') not in ('정상', '검사못함(bash 없음)')]
    moved = [k for k in sorted(set(old) & set(new))
             if old[k].get('경로') != new[k].get('경로')]
    refchg = [k for k in sorted(set(old) & set(new))
              if old[k].get('참조') != new[k].get('참조')]
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    print(f'\n[러너] 문법 오류 {len(syn_bad)} · 경로 이동 {len(moved)} · 참조 변경 {len(refchg)}'
          f' · 추가 {len(added)} · 삭제 {len(removed)}')
    for k in syn_bad:
        print(f'  [문법오류] {k}: {new[k]["문법"]}')
    for k in added:
        print(f'  [추가] {k}')
    for k in removed:
        print(f'  [삭제] {k}')
    bad += len(syn_bad) + len(added) + len(removed)

    print('\n' + ('=' * 60))
    if bad == 0:
        print('판정: 로직 불변 — 함수·상수·CLI·러너 집합에 차이가 없습니다.')
    else:
        print(f'판정: 차이 {bad}건. 위 목록을 확인하세요.')
    print('참고: 경로 이동·참조 변경은 로직이 아니므로 위 집계에 넣지 않았습니다.')
    return bad != 0


def main():
    """지문을 뜨거나 두 Phase 를 비교합니다."""
    ap = argparse.ArgumentParser(
        description='정리 작업의 로직 불변을 함수 단위로 검증합니다.')
    ap.add_argument('--phase', type=str, default=None,
                    help='이 Phase 의 지문을 떠서 저장합니다 (예: 0, 1, 2, 3, 4)')
    ap.add_argument('--compare', type=str, default=None,
                    help='비교의 기준이 될 Phase')
    ap.add_argument('--against', type=str, default=None,
                    help='비교 대상 Phase. 생략하면 --phase 값을 씁니다')
    args = ap.parse_args()

    if args.phase is None and args.compare is None:
        ap.error('--phase 또는 --compare 중 하나는 필요합니다.')

    if args.phase is not None:
        take(args.phase)

    if args.compare is not None:
        target = args.against if args.against is not None else args.phase
        if target is None:
            ap.error('--compare 를 쓰면 --against 또는 --phase 가 필요합니다.')
        if compare(args.compare, target):
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
