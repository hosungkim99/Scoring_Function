#!/usr/bin/env python3
"""설정 파일 한 벌을 읽는 곳. 세 계열(Linear · XGBoost · GNN)이 같은 방언을 씁니다.

왜 한 곳인가
    설정 파서가 계열마다 따로 있으면 방언이 갈라집니다. `extends:` 의 뜻이 서로
    달라지거나, 한쪽만 환경변수를 전개하는 식입니다. 그러면 "같은 설정으로 돌렸다"
    를 말할 수 없게 됩니다. 그래서 읽는 곳을 하나로 둡니다.

규약
    <기반모델>/configs/<이름>.yaml   설정
    <기반모델>/out/models/<이름>/     그 설정으로 돌린 결과
                ├── config_used.yaml  돌릴 때 쓴 설정 사본
                └── ...               결과 파일

    `name:` 이 곧 출력 폴더 이름입니다. 파일 이름과 같게 둡니다.

방언
    extends: <파일>      다른 설정 위에 얹습니다. 상대경로는 자기 폴더 기준.
                         매핑은 재귀 병합, 그 외는 통째로 교체. 순환은 막습니다.
    ${SF_...}            환경변수로 채웁니다(저장소 루트의 paths.env).
                         설정하지 않은 것은 오류를 내지 않고 `/__unset_<이름>__`
                         으로 남겨, 실제로 쓰일 때 "파일 없음" 으로 멈추게 합니다.
    ${SF_PROJECT_ROOT}   설정 파일 위치에서 저절로 정해집니다(저장소 루트).
    ${SF_WORK_DIR}       같은 방식으로 그 계열 폴더.

    pyyaml 이 없으면 GNN 의 내장 파서를 쓰던 것과 달리 여기서는 pyyaml 을 요구합니다.
    세 계열의 환경에 모두 들어 있습니다.

명령줄로도 씁니다
    python shared/src/config_io.py <설정파일> --argv
        args: 를 4_train_full.py 가 받는 꼴(--키 값)로 한 줄에 하나씩 찍습니다.
    python shared/src/config_io.py <설정파일> --dump
        상속과 변수를 다 푼 최종 설정을 YAML 로 찍습니다. 결과 폴더에 넣어 둘 사본입니다.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_VAR = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')


def _expand(value, extra):
    """${VAR} 를 환경변수로 바꿉니다. 없는 것은 티 나게 남깁니다."""
    if isinstance(value, str):
        return _VAR.sub(
            lambda m: os.environ.get(
                m.group(1), extra.get(m.group(1), '/__unset_%s__' % m.group(1))),
            value)
    if isinstance(value, dict):
        return {k: _expand(v, extra) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, extra) for v in value]
    return value


def _merge(base, over):
    """over 가 base 를 덮습니다. 매핑은 재귀, 그 외는 교체."""
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _roots(path: Path):
    """설정 파일 위치에서 저장소 루트와 계열 폴더를 알아냅니다.

    <저장소>/<계열>/configs/<이 파일>  ->  parents[1]=계열, parents[2]=저장소
    """
    p = path.resolve()
    return {'SF_WORK_DIR': str(p.parents[1]), 'SF_PROJECT_ROOT': str(p.parents[2])}


def load(path, _seen=None):
    """설정을 읽습니다. extends 를 타고 올라가 병합하고 ${VAR} 를 풉니다."""
    import yaml

    path = Path(path).resolve()
    _seen = _seen or []
    if path in _seen:
        raise ValueError('설정 상속이 순환합니다: '
                         + ' -> '.join(str(p) for p in _seen + [path]))
    if len(_seen) >= 8:
        raise ValueError('설정 상속이 너무 깊습니다(8단계 초과).')
    if not path.is_file():
        raise FileNotFoundError('설정 파일이 없습니다: %s' % path)

    data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    parent = data.pop('extends', None)
    if parent:
        pp = Path(parent)
        if not pp.is_absolute():
            pp = path.parent / pp
        data = _merge(load(pp, _seen + [path]), data)
    if _seen:                      # 부모를 읽는 중이면 변수는 맨 끝에 한 번만 푼다
        return data
    data = _expand(data, _roots(path))
    data.setdefault('name', path.stem)
    return data


def to_argv(config):
    """`args:` 를 명령줄 인자 목록으로 바꿉니다.

        키: 값     ->  --키 값
        키: true   ->  --키            (값 없는 flag)
        키: false  ->  (넣지 않음)
        키: null   ->  (넣지 않음)

    값이 비어 있는 문자열("")은 그대로 넘깁니다 — `--rand-topk ""` 처럼 '끈다'는
    뜻으로 쓰는 자리가 있습니다.
    """
    argv = []
    for key, value in (config.get('args') or {}).items():
        flag = '--' + str(key)
        if value is True:
            argv.append(flag)
        elif value is False or value is None:
            continue
        else:
            argv += [flag, str(value)]
    return argv


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    path, rest = argv[0], argv[1:]
    cfg = load(path)
    if '--dump' in rest:
        import yaml
        sys.stdout.write(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    elif '--name' in rest:
        print(cfg['name'])
    else:                                   # 기본은 --argv
        for item in to_argv(cfg):
            print(item)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
