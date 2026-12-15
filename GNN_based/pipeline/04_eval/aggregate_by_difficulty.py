#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""이미 나온 pose 점수를 **난이도 구간별로** 다시 집계합니다. 학습도 채점도 하지 않습니다.

**왜** (2026-11-26)

    전체 평가는 쉬운 타겟에 지배당합니다. test331 에서 세어 보면

        구간              타겟   무작위   상한    남은 폭(타겟 환산)
        1~10  어려움        25   0.0395  1.0000   24.0  (33.4%)
        11~50 중간          50   0.3294  1.0000   33.5  (46.7%)
        51~100 쉬움        218   0.9346  1.0000   14.3  (19.9%)

    **타겟 75개에 남은 여지의 80% 가 있습니다.** 쉬운 218개에는 20% 뿐이고, 거기서는
    무작위가 이미 0.9346 이라 모든 채점자가 0.96~0.99 로 뭉칩니다. 전체 평균 하나로는
    그 둘이 섞여 보이지 않습니다.

    그리고 구간을 가르면 순위가 뒤집힙니다. 어려움 구간에서 `gat_pure`(그래프만)와
    `gat_hard`(어려운 타겟 가중)가 0.1200 인데 `gat_hybrid`·`gat_recipe` 는 0.0400 —
    무작위 0.0395 와 같습니다. 전체 평균에서는 정반대 순서입니다.

**왜 val 과 test 를 합치나**

    구간을 가르면 타겟 수가 급히 줄어듭니다(test 만: 어려움 25~29, 중간 50~82).
    val 을 더하면 어려움 58, 중간 137 로 커져 2σ 분해능이 0.065 -> 0.043 수준이 됩니다.
    **전체 248·698 로 가지 않는 이유**는 그 중 77~80% 가 `train` 이기 때문입니다.
    모든 모델이 같은 train 을 썼으니 누수는 대칭이지만 **정도가 다릅니다** — 암기 격차가
    선형 0.0000 에서 22열 xgb 0.1568 까지 벌어지는데, 계열 간 전체 폭이 0.0579 입니다.
    누수 효과가 재려는 차이보다 2.7배 큽니다. 그래서 out-of-sample 만 씁니다.

**[단서] val 은 GNN 에 유리합니다.** GNN 은 조기 종료와 best epoch 선택에 val 을 썼고,
    `gat_hard`·`gat_success` 를 고른 것도 val 입니다. 고전 8칸은 val 을 본 적이 없습니다.
    그래서 이 스크립트는 `val+test` 와 `test` 두 범위를 **나란히** 내놓습니다. 두 값이
    크게 다른 모델은 그 차이가 선택 효과입니다.

**공정성 규칙 — 범위마다 채점자 집합과 시스템 집합을 맞춥니다.**
    어떤 채점자가 val 에만 있고 test 에 없으면 `val+test` 모수가 달라져 표가 거짓이 됩니다.
    그래서 범위마다 **요구한 분할 전부에 예측이 있는 채점자만** 넣고, 시스템도 모든
    채점자의 교집합으로 좁힙니다. 빠진 것은 전부 이름을 찍습니다.

**지표는 03_train/train_classical.py 와 같습니다** — 기대 Top-1(1위 동점 집합 안의 좋은
    포즈 비율). 동점을 배열 순서로 깨지 않습니다. 자기 점검으로 구간을 나누지 않은 전체
    수치를 함께 찍으니 RESULTS.md 와 맞춰 보십시오.

산출물: out/aggregate_by_difficulty/<tag>/
    summary.csv        채점자 × 구간 × 범위 지표표
    paired_tests.csv   구간마다 기준 채점자 대비 짝 검정
    bands.csv          구간 정의와 타겟 수
    report.json        입력·빠진 채점자·자기 점검

실행 예:
    # 기본: val+test 와 test 를 나란히, 구간 1-10 / 11-50 / 51-100
    python aggregate_by_difficulty.py --tag d1 --classical val1

    # 라벨 결함 타겟 제외 (GNN 쪽 354/331 모수와 맞춤)
    python aggregate_by_difficulty.py --tag d1clean --classical val1 \
           --exclude-systems label_issue_systems.csv

    # 구간을 다르게
    python aggregate_by_difficulty.py --tag d2 --classical val1 --bands 1-5,6-25,26-60,61-100

    # test 만
    python aggregate_by_difficulty.py --tag d3 --classical val1 --splits test

의존성: **표준 라이브러리만** 씁니다(csv·math·glob·json). numpy·pandas·torch 가 필요 없어
    로그인 노드나 로컬에서 몇 초에 돕니다. 그래서 Slurm 러너를 두지 않았습니다.
"""
import sys

sys.dont_write_bytecode = True

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'aggregate_by_difficulty_0.1.0'
OUT_NAME = 'aggregate_by_difficulty'

DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))

PRIMARY_THRESHOLD = 2.0
DEFAULT_BANDS = '1-10,11-50,51-100'
# 좋은 포즈가 0개인 타겟은 무엇을 골라도 틀립니다. 모든 채점자가 똑같이 0 을 받아
# 비교를 희석시키므로 기본으로 뺍니다(--include-zero 로 포함).
ZERO_BAND_LABEL = '0 · 풀 수 없음'


# ────────────────────────────────────────────────────────────────────────────
# 쓰기 보호
# ────────────────────────────────────────────────────────────────────────────

def guard_write(path, work_dir):
    resolved = Path(path).resolve()
    root = Path(work_dir).resolve()
    if root not in resolved.parents and resolved != root:
        raise ValueError(f'작업 폴더 밖으로 쓰려고 했습니다: {resolved}\n허용된 뿌리: {root}')
    return resolved


# ────────────────────────────────────────────────────────────────────────────
# 지표 — 03_train/train_classical.py 와 같은 정의
# ────────────────────────────────────────────────────────────────────────────

def avg_ranks(values):
    """동점은 평균 순위. argsort(argsort(v)) 는 동점에 임의의 서로 다른 순위를 줘서
    정수 카운트 열을 과대평가합니다(04_eval 에서 고친 것과 같은 함정)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mid = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = mid
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = avg_ranks(a), avg_ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    da = [x - ma for x in ra]
    db = [x - mb for x in rb]
    num = sum(x * y for x, y in zip(da, db))
    den = math.sqrt(sum(x * x for x in da) * sum(y * y for y in db))
    return (num / den) if den else None


def system_row(poses):
    """타겟 하나. poses = [(score, sc_rmsd), ...]. 점수가 높을수록 좋은 포즈.

    기대 Top-1 = **1위 동점 집합 안에서 좋은 포즈의 비율**. 동점이 없으면 보통 Top-1 과
    같습니다. 동점을 배열 순서로 깨면 "먼저 나온 프로그램"이라는 공짜 사전지식이 섞입니다.
    """
    best = max(s for s, _ in poses)
    tied = [y for s, y in poses if s == best]
    good = [1.0 if y < PRIMARY_THRESHOLD else 0.0 for _, y in poses]
    scores = [s for s, _ in poses]
    rmsds = [y for _, y in poses]
    rho = None
    if len(poses) > 2 and len(set(scores)) > 1 and len(set(rmsds)) > 1:
        got = spearman(scores, rmsds)
        rho = (-got) if got is not None else None   # 부호 반대라 뒤집어 "클수록 좋음"
    return {
        'expected': sum(1 for y in tied if y < PRIMARY_THRESHOLD) / len(tied),
        'random': sum(good) / len(good),
        'oracle': 1.0 if any(g > 0 for g in good) else 0.0,
        'tie': float(len(tied)),
        'rho': rho,
        'n_poses': len(poses),
    }


def mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def paired(a_rows, b_rows, systems):
    """짝 검정. 타겟마다 두 채점자의 기대 Top-1 차이를 내고 그 평균의 흔들림을 봅니다."""
    diff = [a_rows[s]['expected'] - b_rows[s]['expected'] for s in systems]
    n = len(diff)
    if n < 3:
        return None
    mu = sum(diff) / n
    var = sum((x - mu) ** 2 for x in diff) / (n - 1)
    se = math.sqrt(var / n)
    return {'n': n, 'mean_diff': mu, 'paired_se': se,
            'sigma': (mu / se if se else None),
            'wins': sum(1 for x in diff if x > 0),
            'losses': sum(1 for x in diff if x < 0),
            'ties': sum(1 for x in diff if x == 0)}


# ────────────────────────────────────────────────────────────────────────────
# 입력
# ────────────────────────────────────────────────────────────────────────────

def load_good_counts(stats_csv):
    """system_label_stats.csv -> {system_id: 좋은 포즈 수}. 라벨 없는 시스템은 제외."""
    out = {}
    with Path(stats_csv).open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            try:
                labeled = int(float(row.get('n_labeled') or 0))
                good = int(float(row.get('n_near_native') or 0))
            except (TypeError, ValueError):
                continue
            if labeled > 0:          # 라벨이 한 포즈도 없으면 어느 구간에도 못 넣습니다
                out[row['system_id']] = good
    return out


def load_predictions(path):
    """<split>_predictions_<이름>.csv -> {system_id: [(score, sc_rmsd), ...]}"""
    groups = defaultdict(list)
    with Path(path).open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        need = {'system_id', 'pred_score', 'sc_rmsd'}
        if not need <= set(reader.fieldnames or ()):
            return None
        for row in reader:
            try:
                score = float(row['pred_score'])
                rmsd = float(row['sc_rmsd'])
            except (TypeError, ValueError):
                continue
            if math.isfinite(score) and math.isfinite(rmsd):
                groups[row['system_id']].append((score, rmsd))
    return dict(groups)


def load_split_map(split_csv):
    """system_split.csv -> {system_id: 'train'|'val'|'test'}"""
    out = {}
    with Path(split_csv).open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            out[row['system_id']] = row['split']
    return out


def peek_systems(path):
    """system_id 열만 훑습니다. 분할 소속 판정용이라 점수는 읽지 않습니다."""
    out = set()
    with Path(path).open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if 'system_id' not in (reader.fieldnames or ()):
            return out
        for row in reader:
            out.add(row['system_id'])
    return out


def actual_split(systems, split_of, purity_floor=0.95):
    """시스템이 실제로 어느 분할에 속하는지. 파일 이름을 믿지 않기 위한 것입니다.

    **왜 필요한가**: `04_eval/evaluate_ranking.py` 는 `--split val` 로 돌려도 예측 파일을
    `test_predictions_*` 로 씁니다(그 파일 778줄의 이름이 고정). 이름을 믿으면 val 결과를
    test 로 읽습니다. 실제로 그렇게 읽었습니다(2026-11-26, d1 / d1clean).
    """
    counts = Counter(split_of.get(s, '(분할없음)') for s in systems)
    if not counts:
        return None, 0.0, {}
    top, n = counts.most_common(1)[0]
    purity = n / sum(counts.values())
    if purity < purity_floor or top == '(분할없음)':
        return None, purity, dict(counts)
    return top, purity, dict(counts)


def discover(dirs, split):
    """{채점자 이름: 경로}. 같은 이름이 여러 폴더에 있으면 먼저 준 폴더가 이깁니다."""
    found = {}
    prefix = f'{split}_predictions_'
    for directory in dirs:
        directory = Path(directory)
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob(f'{prefix}*.csv')):
            name = path.name[len(prefix):-len('.csv')]
            found.setdefault(name, path)
    return found


def read_exclude(path):
    out = set()
    if not path:
        return out
    with Path(path).open(newline='', encoding='utf-8') as handle:
        head = handle.readline()
        handle.seek(0)
        if ',' in head:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header and header[0].strip() and header[0].strip() != 'system_id':
                out.add(header[0].strip())
            for row in reader:
                if row and row[0].strip():
                    out.add(row[0].strip())
        else:
            for line in handle:
                line = line.strip()
                if line and not line.startswith('#'):
                    out.add(line)
    return out


def parse_bands(text):
    bands = []
    for chunk in text.split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        if '-' not in chunk:
            raise ValueError(f'구간 형식이 틀렸습니다: {chunk!r} (예: 1-10)')
        lo, hi = chunk.split('-', 1)
        lo, hi = int(lo), int(hi)
        if lo > hi:
            raise ValueError(f'구간의 아래가 위보다 큽니다: {chunk!r}')
        bands.append((f'{lo}~{hi}', lo, hi))
    if not bands:
        raise ValueError('구간이 비었습니다.')
    return bands


# ────────────────────────────────────────────────────────────────────────────
# 본체
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='이미 나온 pose 점수를 난이도 구간별로 다시 집계합니다(학습·채점 없음).')
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument('--tag', required=True, help='산출물 폴더 이름')
    parser.add_argument('--stats', type=Path, default=None,
                        help='기본 <work-dir>/out/prepare_splits/system_label_stats.csv')
    parser.add_argument('--eval-dir', type=Path, default=None,
                        help='기본 <work-dir>/out/evaluate_ranking')
    parser.add_argument('--classical', nargs='*', default=(),
                        help='out/train_classical 아래 태그 이름, 또는 임의 경로. 여러 개 가능')
    parser.add_argument('--splits', default='val,test',
                        help="합칠 분할. 기본 'val,test'. 'test' 만도 됩니다")
    parser.add_argument('--bands', default=DEFAULT_BANDS,
                        help=f'좋은 포즈 수 구간. 기본 {DEFAULT_BANDS}')
    parser.add_argument('--include-zero', action='store_true',
                        help='좋은 포즈 0개 타겟도 한 구간으로 보고(모든 채점자가 0 입니다)')
    parser.add_argument('--exclude-systems', default=None,
                        help='제외할 시스템 목록(평문 또는 첫 열이 system_id 인 CSV)')
    parser.add_argument('--reference', default='gat_hybrid',
                        help='짝 검정 기준 채점자. 기본 gat_hybrid')
    parser.add_argument('--split-map', type=Path, default=None,
                        help='기본 <work-dir>/out/prepare_splits/system_split.csv. '
                             '예측 파일이 실제로 어느 분할인지 이것으로 판정합니다')
    parser.add_argument('--trust-filenames', action='store_true',
                        help='파일 이름의 접두사를 그대로 믿습니다(권하지 않음). '
                             'evaluate_ranking.py 는 --split val 로도 test_ 이름을 씁니다')
    parser.add_argument('--keep-outliers', action='store_true',
                        help='타겟 수가 다른 채점자도 버리지 않고 전부 교집합합니다. '
                             '한 폴더에 여러 번 돌린 결과가 섞였으면 모수가 0 이 될 수 있습니다')
    parser.add_argument('--min-band', type=int, default=5,
                        help='이보다 타겟이 적은 구간은 표에서 빼고 경고만 (기본 5)')
    parser.add_argument('--top', type=int, default=0,
                        help='구간마다 상위 N 개만 화면에 찍기(0 = 전부). CSV 는 항상 전부')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    stats_csv = args.stats or (work_dir / 'out' / 'prepare_splits' / 'system_label_stats.csv')
    eval_dir = args.eval_dir or (work_dir / 'out' / 'evaluate_ranking')
    split_map = args.split_map or (work_dir / 'out' / 'prepare_splits' / 'system_split.csv')
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    for name in splits:
        if name not in ('val', 'test'):
            raise ValueError(f'--splits 는 val/test 만 받습니다: {name}')
    bands = parse_bands(args.bands)

    # 고전 칸 폴더 풀기
    classical_dirs = []
    base = work_dir / 'out' / 'train_classical'
    for item in args.classical:
        candidate = Path(item)
        if not candidate.is_dir():
            candidate = base / item
        if not candidate.is_dir():
            available = sorted(p.name for p in base.glob('*')) if base.is_dir() else []
            raise FileNotFoundError(
                f'고전 칸 폴더를 못 찾았습니다: {item}\n'
                f'  있는 태그: {available or "(out/train_classical 가 없습니다)"}')
        classical_dirs.append(candidate)
    source_dirs = [eval_dir] + classical_dirs

    out_dir = guard_write(work_dir / 'out' / OUT_NAME / args.tag, work_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f'비어 있지 않은 폴더입니다(--overwrite 또는 mv): {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    print(VERSION, flush=True)
    print(f'  라벨 통계   : {stats_csv}', flush=True)
    print(f'  분할 대조표 : {split_map}'
          + ('  (--trust-filenames: 안 씁니다)' if args.trust_filenames else ''), flush=True)
    print(f'  평가 폴더   : {eval_dir}', flush=True)
    print(f'  고전 폴더   : {[str(d) for d in classical_dirs] or "(없음)"}', flush=True)
    print(f'  합칠 분할   : {splits}', flush=True)
    print(f'  구간        : {[b[0] for b in bands]}'
          + ('  + 0개 구간' if args.include_zero else ''), flush=True)
    print(f'  산출물      : {out_dir}', flush=True)
    print('', flush=True)

    good = load_good_counts(stats_csv)
    exclude = read_exclude(args.exclude_systems)
    print(f'라벨 있는 시스템: {len(good):,}'
          + (f' · 제외 목록 {len(exclude)}' if exclude else ''), flush=True)

    # ── 채점자 모으기 — 파일 **이름이 아니라 실제 분할 소속**으로 가릅니다 ──
    # evaluate_ranking.py 는 `--split val` 로 돌려도 파일을 `test_predictions_*` 로
    # 씁니다(그 파일 778줄의 이름이 고정). 이름을 믿으면 val 결과를 test 로 읽습니다.
    per_split = {'val': {}, 'test': {}}
    relabeled, undecided = [], []
    if args.trust_filenames:
        for split in ('val', 'test'):
            per_split[split] = discover(source_dirs, split)
        print('** --trust-filenames: 파일 이름을 그대로 믿습니다. '
              'val 결과를 test 로 읽을 수 있습니다. **', flush=True)
    else:
        split_of = load_split_map(split_map)
        for claimed in ('val', 'test'):
            for name, path in discover(source_dirs, claimed).items():
                real, purity, counts = actual_split(peek_systems(path), split_of)
                if real is None:
                    undecided.append((name, claimed, purity, counts))
                    continue
                if real != claimed:
                    relabeled.append((name, claimed, real, purity))
                per_split[real].setdefault(name, path)
    for split in ('val', 'test'):
        print(f'  {split:<5}: 채점자 {len(per_split[split])} 개', flush=True)
    if relabeled:
        print('', flush=True)
        print(f'** 파일 이름과 실제 분할이 다릅니다 — {len(relabeled)} 개를 바로잡았습니다 **',
              flush=True)
        groups = defaultdict(list)
        for name, claimed, real, purity in relabeled:
            groups[(claimed, real)].append(name)
        for (claimed, real), names in sorted(groups.items()):
            print(f'   {claimed}_predictions_* 인데 실제로는 {real}  ({len(names)} 개): '
                  + ', '.join(sorted(names)[:6])
                  + (' …' if len(names) > 6 else ''), flush=True)
        print('   ^ evaluate_ranking.py 778줄이 파일명을 test_predictions_ 로 고정해 두어, '
              '--split val 로 돌리면 test 예측 파일을 덮습니다.', flush=True)
    if undecided:
        print('', flush=True)
        print(f'** 분할을 판정할 수 없어 뺀 채점자 {len(undecided)} 개 **', flush=True)
        for name, claimed, purity, counts in undecided[:8]:
            print(f'   {name} ({claimed}_ 이름) · 최대 비중 {purity:.2f} · {counts}', flush=True)
    for split in splits:
        if not per_split[split]:
            raise FileNotFoundError(
                f'{split} 분할에 속한 예측 파일이 없습니다.\n'
                f'  찾은 곳: {[str(d) for d in source_dirs]}\n'
                f'  04_eval/evaluate_ranking.py --split {split} --predictions-for-baselines '
                f'를 돌리고, 산출물을 {split}_predictions_* 로 옮기세요.')

    # 범위 = 분할의 부분집합. val+test 와 test 를 나란히 냅니다.
    scopes = []
    if len(splits) > 1:
        scopes.append(('+'.join(splits), list(splits)))
    for split in splits:
        scopes.append((split, [split]))

    summary_rows, paired_rows, band_rows = [], [], []
    report_scopes = {}

    for scope_name, scope_splits in scopes:
        # 모든 분할에 있는 채점자만. 없으면 모수가 달라져 표가 거짓이 됩니다.
        common = set(per_split[scope_splits[0]])
        for split in scope_splits[1:]:
            common &= set(per_split[split])
        missing = {}
        for split in scope_splits:
            gone = sorted(set(per_split[split]) - common)
            if gone:
                missing[split] = gone
        names = sorted(common)

        # 점수 적재
        rows_by_name = {}
        for name in names:
            merged = {}
            for split in scope_splits:
                got = load_predictions(per_split[split][name])
                if got is None:
                    merged = None
                    break
                merged.update(got)
            if merged is None:
                continue
            table = {}
            for sysid, poses in merged.items():
                if sysid in exclude or sysid not in good:
                    continue
                table[sysid] = system_row(poses)
            rows_by_name[name] = table

        # ── 모수 정하기 ───────────────────────────────────────────────────
        # 한 폴더에 여러 번 돌린 결과가 섞이면 채점자마다 타겟 수가 다릅니다.
        # **실제로 겪었습니다** — `test_predictions_` 이름인데 427개(val 타겟 수)가 든
        # 파일 둘이 331개짜리들과 같은 폴더에 있었습니다. 전부 교집합하면 조용히 0 이
        # 되므로, **가장 흔한 타겟 수**를 기준 모수로 잡고 그걸 못 덮는 채점자를
        # 이름·타겟 수와 함께 떨어냅니다.
        sets = {n: set(t) for n, t in rows_by_name.items()}
        outliers, modal = {}, None
        if sets:
            counts = Counter(len(s) for s in sets.values())
            modal = counts.most_common(1)[0][0]
            if args.keep_outliers:
                systems = set.intersection(*sets.values())
            else:
                core = [n for n, s in sets.items() if len(s) == modal]
                systems = set.intersection(*[sets[n] for n in core])
                outliers = {n: len(s) for n, s in sets.items() if not systems <= s}
                for name in outliers:
                    rows_by_name.pop(name, None)
        else:
            systems = set()

        print('', flush=True)
        print('=' * 78, flush=True)
        print(f'범위 {scope_name} — 채점자 {len(rows_by_name)} · 공통 타겟 {len(systems):,}'
              + (f' · 가장 흔한 타겟 수 {modal}' if modal is not None else ''), flush=True)
        if outliers:
            print(f'  ** 타겟 수가 달라 뺀 채점자 {len(outliers)} 개: '
                  + ', '.join(f'{n}({c})' for n, c in sorted(outliers.items())) + ' **',
                  flush=True)
            print('  ^ 한 폴더에 여러 번 돌린 결과가 섞여 있습니다. 옛 파일을 mv 로 치우거나 '
                  '--keep-outliers 로 전부 교집합하십시오.', flush=True)
        if missing:
            for split, gone in missing.items():
                print(f'  ** {split} 에 예측이 없어 이 범위에서 뺀 채점자 {len(gone)} 개: '
                      f'{", ".join(gone)} **', flush=True)
            print('  ^ 모든 분할에 예측이 있어야 모수가 같습니다. 채우려면 그 분할에서 '
                  'evaluate_ranking.py 를 --predictions-for-baselines 로 다시 돌리세요.',
                  flush=True)
        print('=' * 78, flush=True)

        # 자기 점검 — 구간을 나누지 않은 전체 수치
        if systems:
            ref_all = sorted(rows_by_name, key=lambda n: -mean(
                [rows_by_name[n][s]['expected'] for s in systems]))
            print(f'자기 점검 — 구간 없이 전체 {len(systems):,} 타겟 (RESULTS.md 와 맞춰 보세요)',
                  flush=True)
            for name in ref_all[:6]:
                table = rows_by_name[name]
                print('   %-22s 기대Top-1 %.4f  무작위 %.4f  상한 %.4f' % (
                    name,
                    mean([table[s]['expected'] for s in systems]),
                    mean([table[s]['random'] for s in systems]),
                    mean([table[s]['oracle'] for s in systems])), flush=True)
            print('', flush=True)

        use_bands = list(bands)
        if args.include_zero:
            use_bands = [(ZERO_BAND_LABEL, 0, 0)] + use_bands

        scope_note = {}
        for label, lo, hi in use_bands:
            keep = sorted(s for s in systems if lo <= good[s] <= hi)
            band_rows.append({'scope': scope_name, 'band': label,
                              'good_poses_min': lo, 'good_poses_max': hi,
                              'n_systems': len(keep)})
            if len(keep) < args.min_band:
                print(f'[{label}] 타겟 {len(keep)} 개 — --min-band {args.min_band} 미달이라 '
                      f'표에서 뺍니다.', flush=True)
                continue

            any_table = rows_by_name[next(iter(rows_by_name))]
            rnd = mean([any_table[s]['random'] for s in keep])
            orc = mean([any_table[s]['oracle'] for s in keep])
            span = (orc - rnd) if None not in (rnd, orc) else None

            ranked = sorted(
                rows_by_name,
                key=lambda n: -mean([rows_by_name[n][s]['expected'] for s in keep]))
            print('', flush=True)
            print(f'[{label}] 타겟 {len(keep):,} · 무작위 {rnd:.4f} · 상한 {orc:.4f} '
                  f'· 폭 {span:.4f}', flush=True)
            shown = ranked if args.top <= 0 else ranked[:args.top]
            for name in shown:
                table = rows_by_name[name]
                exp = mean([table[s]['expected'] for s in keep])
                share = (100.0 * (exp - rnd) / span) if span else None
                rho = mean([table[s]['rho'] for s in keep])
                print('   %-22s %.4f   폭의 %6s   rho %6s   동점 %5.2f' % (
                    name, exp,
                    ('%.1f%%' % share) if share is not None else '-',
                    ('%+.3f' % rho) if rho is not None else '-',
                    mean([table[s]['tie'] for s in keep])), flush=True)
            if args.top > 0 and len(ranked) > args.top:
                print(f'   ... 나머지 {len(ranked) - args.top} 개는 summary.csv 에', flush=True)

            for name in ranked:
                table = rows_by_name[name]
                exp = mean([table[s]['expected'] for s in keep])
                rho = mean([table[s]['rho'] for s in keep])
                rho_n = sum(1 for s in keep if table[s]['rho'] is not None)
                summary_rows.append({
                    'scope': scope_name, 'band': label, 'scorer': name,
                    'n_systems': len(keep),
                    'top1_expected': round(exp, 4),
                    'random': round(rnd, 4), 'oracle': round(orc, 4),
                    'gain_vs_random': round(exp - rnd, 4),
                    'headroom_share_pct': (round(100.0 * (exp - rnd) / span, 1)
                                           if span else None),
                    'spearman': (round(rho, 4) if rho is not None else None),
                    'spearman_n': rho_n,
                    'tie_size': round(mean([table[s]['tie'] for s in keep]), 2),
                })

            # 짝 검정 — 기준 채점자 대비
            ref = args.reference if args.reference in rows_by_name else ranked[0]
            if ref != args.reference:
                scope_note[label] = (f'기준 {args.reference} 가 없어 {ref} 로 대신했습니다')
            hits = []
            for name in ranked:
                if name == ref:
                    continue
                got = paired(rows_by_name[ref], rows_by_name[name], keep)
                if got is None:
                    continue
                paired_rows.append({
                    'scope': scope_name, 'band': label, 'a': ref, 'b': name,
                    'metric': 'top1_expected',
                    'n': got['n'], 'mean_diff': round(got['mean_diff'], 4),
                    'paired_se': round(got['paired_se'], 4),
                    'sigma': (round(got['sigma'], 2) if got['sigma'] is not None else None),
                    'wins': got['wins'], 'losses': got['losses'], 'ties': got['ties'],
                })
                if got['sigma'] is not None and abs(got['sigma']) >= 2.0:
                    hits.append((got['sigma'], name, got))
            two_sigma = 2.0 * (paired(rows_by_name[ref],
                                      rows_by_name[ranked[-1]], keep) or {}).get(
                'paired_se', float('nan'))
            print(f'   짝 검정 기준 {ref} · 이 구간 2σ 가늠 {two_sigma:.4f} '
                  f'(= 타겟 {two_sigma * len(keep):.1f}개)', flush=True)
            if hits:
                for sig, name, got in sorted(hits, key=lambda h: -abs(h[0])):
                    print('     vs %-20s %+.4f ± %.4f (%+.2f σ) 승 %3d 패 %3d' % (
                        name, got['mean_diff'], got['paired_se'], sig,
                        got['wins'], got['losses']), flush=True)
            else:
                print('     2σ 를 넘는 상대가 없습니다 — 이 구간에서는 전부 구분되지 않습니다.',
                      flush=True)

        report_scopes[scope_name] = {
            'splits': scope_splits, 'scorers': sorted(rows_by_name),
            'n_common_systems': len(systems),
            'modal_system_count': modal,
            'missing_by_split': missing,
            'dropped_outliers': outliers,
            'notes': scope_note,
        }

    # ── 기록 ──────────────────────────────────────────────────────────────
    def write_csv(path, rows):
        path = guard_write(path, work_dir)
        if not rows:
            path.write_text('', encoding='utf-8')
            return str(path)
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return str(path)

    written = [write_csv(out_dir / 'summary.csv', summary_rows),
               write_csv(out_dir / 'paired_tests.csv', paired_rows),
               write_csv(out_dir / 'bands.csv', band_rows)]
    report = {
        'version': VERSION,
        'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'inputs': {
            'stats_csv': str(stats_csv), 'eval_dir': str(eval_dir),
            'classical_dirs': [str(d) for d in classical_dirs],
            'splits': splits, 'bands': args.bands,
            'include_zero': args.include_zero,
            'exclude_systems_file': args.exclude_systems,
            'excluded_count': len(exclude),
            'reference': args.reference, 'min_band': args.min_band,
            'split_map': str(split_map), 'trust_filenames': args.trust_filenames,
        },
        'filename_vs_actual_split': {
            'relabeled': [{'scorer': n, 'filename_says': c, 'actually': r,
                           'purity': round(p, 4)} for n, c, r, p in relabeled],
            'undecided': [{'scorer': n, 'filename_says': c, 'top_share': round(p, 4),
                           'counts': k} for n, c, p, k in undecided],
            'note': ('evaluate_ranking.py 778줄이 파일명을 test_predictions_ 로 고정해 두어 '
                     '--split val 로 돌리면 test 예측 파일을 덮습니다.'),
        },
        'metric': 'top1_expected (1위 동점 집합 안 좋은 포즈 비율) · 경계 2.0A',
        'caveat': ('val 은 GNN 의 조기 종료·best epoch 선택에 쓰였고 고전 칸은 val 을 '
                   '본 적이 없습니다. val+test 와 test 범위를 함께 보십시오.'),
        'scopes': report_scopes,
        'outputs': written,
    }
    guard_write(out_dir / 'report.json', work_dir).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    guard_write(out_dir / 'RUN_COMPLETE.json', work_dir).write_text(
        json.dumps({'version': VERSION, 'finished_utc': report['finished_utc'],
                    'scopes': [s[0] for s in scopes]}, ensure_ascii=False, indent=2),
        encoding='utf-8')

    print('', flush=True)
    print(f'기록: {out_dir}', flush=True)
    print('  summary.csv · paired_tests.csv · bands.csv · report.json', flush=True)


if __name__ == '__main__':
    main()
