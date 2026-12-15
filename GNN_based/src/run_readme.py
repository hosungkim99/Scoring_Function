#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""산출물 폴더에 README.md 를 남기는 공용 함수.

[프로젝트 규칙] `pipeline/` 의 모든 실행 스크립트는 끝날 때 자기 산출물 폴더
(`out/<script_name>/`)에 README.md 를 **자동으로** 남깁니다. 그 폴더만 열어봐도
파일 하나하나가 무엇이고, 어떤 열·키를 담고 있고, 다음 단계가 어떻게 쓰는지 알 수
있어야 합니다.

README 를 손으로 쓰지 않는 이유: 데이터가 바뀌면 손으로 쓴 설명은 조용히 어긋납니다.
여기서는 실행할 때마다 **그 실행의 실제 숫자**로 다시 씁니다.

쓰는 법 (각 파이프라인 스크립트에서):

    readme = _load_src_module('run_readme')
    readme.write_run_readme(
        out_dir, writer=write_text, script='prepare_splits.py',
        title='...', intro=['...'], files=[...], stats=[('이름', 값), ...])

`writer` 는 호출하는 쪽의 경로 보호를 통과하는 저장 함수입니다
(`writer(path, text, overwrite)` 형태). WORK_DIR 밖으로 새지 않게 하려는 것입니다.
"""
from datetime import datetime, timezone

VERSION = 'run_readme_1.0.0'

# 파일 종류별 표시 이름.
KIND_LABEL = {'csv': 'CSV', 'json': 'JSON', 'txt': '텍스트(한 줄에 하나)',
              'parquet': 'Parquet', 'lmdb': 'LMDB', 'pt': '파일 조각',
              'blobpack': '단일 바이너리', 'pickle': 'pickle'}


def _fmt_count(value):
    """숫자는 천 단위로 끊고, 없으면 빈 칸."""
    if value is None:
        return ''
    if isinstance(value, bool):
        return 'O' if value else 'X'
    if isinstance(value, int):
        return f'{value:,}'
    return str(value)


def _table(header, rows):
    """마크다운 표를 만듭니다. 빈 행이면 아무것도 내지 않습니다."""
    if not rows:
        return []
    out = ['| ' + ' | '.join(header) + ' |',
           '|' + '|'.join('---' for _ in header) + '|']
    for row in rows:
        cells = [str(c).replace('|', '\\|').replace('\n', ' ') for c in row]
        out.append('| ' + ' | '.join(cells) + ' |')
    return out


def render_run_readme(*, script, title, intro=(), files=(), stats=(),
                      notes=(), produced_by=None, generated_at=None):
    """README 본문(마크다운 문자열)을 만듭니다.

    files 의 각 항목은 아래 키를 갖습니다(없는 키는 생략됩니다).
      name      : 파일 이름 (필수)
      role      : 한 줄 역할 설명 (필수)
      kind      : 'csv' | 'json' | 'txt' | 'parquet' | 'lmdb' | 'pt'
      rows      : 행 수 또는 항목 수
      columns   : [(열 이름, 설명), ...]   — CSV 용
      keys      : [(키 이름, 설명), ...]   — JSON 용
      next_step : 다음 단계가 이 파일을 어떻게 쓰는지
      caution   : 주의할 점(누수·분모 등)
    """
    when = generated_at or datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    lines = [f'# {title}', '',
             f'`{script}` 가 실행될 때마다 **자동으로 다시 쓰는 문서입니다.** '
             f'손으로 고치지 마세요 — 다음 실행에서 덮어써집니다.', '',
             f'- 생성 시각: {when}',
             f'- 생성한 스크립트: `{script}`']
    if produced_by:
        lines.append(f'- 스크립트 버전: `{produced_by}`')
    lines.append('')

    if intro:
        lines += list(intro) + ['']

    if stats:
        lines += ['## 이번 실행의 숫자', '']
        lines += _table(['항목', '값'], [(k, _fmt_count(v)) for k, v in stats])
        lines.append('')

    if files:
        lines += ['## 파일 한눈에', '']
        rows = []
        for f in files:
            size = _fmt_count(f.get('rows'))
            unit = ''
            if size:
                kind = f.get('kind')
                unit = ' 행' if kind in ('csv', 'parquet') else (
                    ' 레코드' if kind in ('blobpack', 'lmdb', 'pt') else ' 줄')
            rows.append((f'`{f["name"]}`', KIND_LABEL.get(f.get('kind'), ''),
                         size + unit, f['role']))
        lines += _table(['파일', '형식', '크기', '역할'], rows)
        lines.append('')

        lines += ['## 파일별 상세', '']
        for f in files:
            lines += [f'### `{f["name"]}`', '', f['role'], '']
            if f.get('columns'):
                lines += _table(['열', '뜻'],
                                [(f'`{c}`', d) for c, d in f['columns']]) + ['']
            if f.get('keys'):
                lines += _table(['키', '뜻'],
                                [(f'`{k}`', d) for k, d in f['keys']]) + ['']
            if f.get('next_step'):
                lines += [f'**다음 단계에서:** {f["next_step"]}', '']
            if f.get('caution'):
                lines += [f'> ⚠️ {f["caution"]}', '']

    if notes:
        lines += ['## 읽을 때 주의할 점', '']
        lines += [f'- {n}' for n in notes]
        lines.append('')

    return '\n'.join(lines).rstrip() + '\n'


def write_run_readme(out_dir, *, writer, script, title, intro=(), files=(),
                     stats=(), notes=(), produced_by=None, generated_at=None):
    """README.md 를 산출물 폴더에 저장하고 저장된 경로를 돌려줍니다.

    writer 는 호출하는 쪽의 보호를 통과하는 저장 함수입니다:
    writer(path, text, overwrite) 형태여야 합니다. README 는 실행 기록이므로
    항상 덮어씁니다.
    """
    text = render_run_readme(script=script, title=title, intro=intro, files=files,
                             stats=stats, notes=notes, produced_by=produced_by,
                             generated_at=generated_at)
    from pathlib import Path
    return writer(Path(out_dir) / 'README.md', text, True)
