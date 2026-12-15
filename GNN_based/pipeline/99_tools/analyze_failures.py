#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실패 분석 — 모델이 **어떤 타겟에서 왜 틀리는가**.

왜 이게 필요한가. global feature 를 쓰는 모델은 손실을 바꾸든(listwise, success),
그래프를 잇든(intra5), 학습을 끝까지 돌리든(recipe), seed 를 바꾸든 val 기대 Top-1 이
0.726~0.731 에 모였습니다. 여덟 가지 변형이 같은 자리라면 설정이 아니라 **입력이
가진 정보의 한계**로 읽는 것이 맞습니다. 상한(0.8665)까지 13.6%p 가 남아 있는데,
새 피처를 궁리하기 전에 그 남은 타겟들이 어떤 모양인지부터 봐야 합니다. 그걸 모르고
피처를 만들면 손실 실험처럼 또 헛돕니다.

이 스크립트는 **아무것도 학습하지 않고 아무 점수도 새로 내지 않습니다.** 평가가 이미
써 둔 포즈별 예측을 읽어 타겟을 셋으로 나누고, 놓친 타겟의 모양을 셉니다.

  맞힘          1등으로 고른 포즈가 기준(2Å) 안
  풀 수 없음    기준 안의 포즈가 하나도 없음 — 어떤 채점자도 못 맞힙니다
  놓침          기준 안의 포즈가 있는데 못 고름  <- 분석 대상

놓친 타겟마다 보는 것:
  - 좋은 포즈 중 **모델 순위가 가장 높았던 것이 몇 등**이었나
      2~5등이면 "아깝게 밀린" 실패 -> 미세한 변별력의 문제
      50등이면 "전혀 못 알아본" 실패 -> 지금 입력에 없는 정보가 필요
  - 좋은 포즈가 **몇 개**였나 (1~2개뿐이면 합의도가 구조적으로 못 찾습니다)
  - 좋은 포즈가 **어느 예측 프로그램**에 있었나, 모델은 어느 프로그램을 골랐나
  - 고른 포즈가 **얼마나 틀렸나** (2.1Å 인지 8Å 인지)
  - 리간드 크기 (캐시를 읽을 수 있을 때만)

[test 봉인] 이 분석은 정답(sc_rmsd)을 들여다보는 일입니다. test 에 대해 돌리면 그
결과를 보고 모델을 고치게 되어 test 가 더 이상 블라인드가 아니게 됩니다. 그래서
마지막 평가가 test 였으면 **거부합니다**(`--allow-test` 로만 풉니다).

입력 (읽기 전용):
    out/evaluate_ranking/eval_report.json                 어느 split 을 평가했는지
    out/evaluate_ranking/<split>_predictions_<채점자>.csv  포즈별 점수·순위·sc_rmsd
    out/prepare_splits/<split>.csv                        예측 프로그램·seed·sample
    out/extract_features/ (선택)                           리간드 원자 수

산출물: out/analyze_failures/
    <채점자>_<split>_targets.csv     타겟마다 한 줄
    <채점자>_<split>_summary.json    아래 화면 요약과 같은 내용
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
import importlib.util
import json
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'analyze_failures_1.0.0'
OUT_NAME = 'analyze_failures'
EVAL_STAGE = 'evaluate_ranking'
SPLIT_STAGE = 'prepare_splits'
FEATURE_STAGE = 'extract_features'
DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))

BIG = 10 ** 9
# (이상, 이하, 이름) — 정수 구간, 양 끝 포함
RANK_BINS = ((2, 3, '2~3등'), (4, 5, '4~5등'), (6, 10, '6~10등'),
             (11, 25, '11~25등'), (26, 50, '26~50등'), (51, BIG, '51등 이하'))
GOOD_BINS = ((1, 2, '1~2개'), (3, 5, '3~5개'), (6, 10, '6~10개'),
             (11, 25, '11~25개'), (26, 50, '26~50개'), (51, BIG, '51개 이상'))
# (이상, 미만, 이름) — 실수 구간
RMSD_BINS = ((0.0, 2.5, '2.5Å 미만'), (2.5, 3.0, '2.5~3Å'), (3.0, 4.0, '3~4Å'),
             (4.0, 8.0, '4~8Å'), (8.0, float('inf'), '8Å 이상'))

_WRITE_ROOT = None


def _guard_write(path):
    if _WRITE_ROOT is None:
        raise RuntimeError('쓰기 루트가 등록되지 않았습니다.')
    target = Path(os.path.abspath(path))
    try:
        target.relative_to(_WRITE_ROOT)
    except ValueError:
        raise RuntimeError(f'WORK_DIR 밖으로 쓰려고 했습니다(거부): {target}') from None
    return target


def write_json(path, value):
    target = _guard_write(path)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n',
                      encoding='utf-8')
    return target


def write_csv(path, rows, fields):
    target = _guard_write(path)
    with target.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fields})
    return target


def load_src_module(name):
    found = next((d / 'src' / f'{name}.py' for d in Path(__file__).resolve().parents
                  if (d / 'src' / f'{name}.py').is_file()), None)
    if found is None:
        raise RuntimeError(f'src/{name}.py 를 찾지 못했습니다.')
    spec = importlib.util.spec_from_file_location(f'gnn_src_{name}', found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ────────────────────────────────────────────────────────────────────────────
# 읽기
# ────────────────────────────────────────────────────────────────────────────

def read_predictions(path):
    """{system_id: [포즈 dict, ...]} — 평가가 써 둔 포즈별 예측."""
    groups = {}
    with Path(path).open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(row['system_id'], []).append({
                'pose_id': row['pose_id'],
                'score': float(row['pred_score']),
                'rank': int(row['pred_rank']),
                'rmsd': float(row['sc_rmsd'])})
    return groups


def read_pose_programs(path):
    """{pose_id: 예측 프로그램 이름} — split CSV 의 model 열."""
    programs = {}
    with Path(path).open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            programs[row['pose_id']] = row.get('model') or '미확인'
    return programs


def read_ligand_sizes(work_dir, picks):
    """{system_id: 리간드 원자 수}. 캐시를 못 읽으면 빈 dict 와 이유를 돌려줍니다.

    리간드는 한 타겟의 모든 포즈에서 같으므로 포즈 하나만 읽으면 됩니다.
    """
    try:
        import numpy as np
        reader = load_src_module('pose_cache').CacheReader(work_dir / 'out' / FEATURE_STAGE)
    except Exception as exc:                       # 캐시가 없어도 본 분석은 계속합니다
        return {}, f'{type(exc).__name__}: {exc}'
    sizes = {}
    try:
        for system_id, pose_id in picks.items():
            try:
                record = reader.get(pose_id)
            except KeyError:
                continue
            sizes[system_id] = int(np.asarray(record['is_ligand']).astype(bool).sum())
    finally:
        reader.close()
    return sizes, None


# ────────────────────────────────────────────────────────────────────────────
# 분석
# ────────────────────────────────────────────────────────────────────────────

def int_bin(value, bins):
    for low, high, name in bins:
        if low <= value <= high:
            return name
    return '기타'


def real_bin(value, bins):
    for low, high, name in bins:
        if low <= value < high:
            return name
    return '기타'


def analyze_target(system_id, poses, programs, threshold, all_programs):
    """타겟 하나를 맞힘 / 풀 수 없음 / 놓침 으로 나누고 모양을 적습니다."""
    poses = sorted(poses, key=lambda p: p['rank'])
    picked = poses[0]
    good = [p for p in poses if p['rmsd'] < threshold]
    best = min(poses, key=lambda p: p['rmsd'])
    if picked['rmsd'] < threshold:
        category = 'hit'
    elif not good:
        category = 'unwinnable'
    else:
        category = 'missed'

    picked_program = programs.get(picked['pose_id'], '미확인')
    good_by_program = {name: 0 for name in all_programs}
    for pose in good:
        name = programs.get(pose['pose_id'], '미확인')
        good_by_program[name] = good_by_program.get(name, 0) + 1

    row = {
        'system_id': system_id, 'category': category,
        'n_poses': len(poses), 'n_good': len(good),
        'good_fraction': round(len(good) / len(poses), 4),
        'picked_pose_id': picked['pose_id'], 'picked_program': picked_program,
        'picked_rmsd': round(picked['rmsd'], 4),
        'best_rmsd': round(best['rmsd'], 4),
        'best_program': programs.get(best['pose_id'], '미확인'),
        'best_pose_rank': best['rank'],
        # 좋은 포즈 가운데 모델이 가장 높이 올린 것의 순위. 놓친 타겟에서 2 이상입니다.
        'first_good_rank': min((p['rank'] for p in good), default=''),
        'programs_with_good': '+'.join(n for n in all_programs if good_by_program.get(n)),
        # 모델이 고른 프로그램 안에 좋은 포즈가 있었는가.
        #   True  = 프로그램은 맞게 골랐는데 그 안에서 포즈를 틀림
        #   False = 프로그램부터 틀림
        'picked_program_has_good': bool(good_by_program.get(picked_program)),
    }
    for name in all_programs:
        row[f'good_{name}'] = good_by_program.get(name, 0)

    # --pairs 용 재료. 타겟 표(csv)에는 쓰지 않습니다.
    #   first_good = 좋은 포즈 중 모델이 가장 높이 올린 것
    #   first_bad  = 틀린 포즈 중 모델이 가장 높이 올린 것
    first_good = good[0] if good else None            # poses 가 순위순이라 good 도 순위순
    first_bad = next((p for p in poses if p['rmsd'] >= threshold), None)
    row['_picked_score'] = picked['score']
    row['_score_std'] = statistics.pstdev(p['score'] for p in poses) if len(poses) > 1 else 0.0
    for tag, pose in (('first_good', first_good), ('first_bad', first_bad)):
        row[f'_{tag}_pose_id'] = pose['pose_id'] if pose else None
        row[f'_{tag}_program'] = programs.get(pose['pose_id'], '미확인') if pose else None
        row[f'_{tag}_score'] = pose['score'] if pose else None
    return row


def count_by(rows, key_fn, order):
    counts = {name: 0 for name in order}
    for row in rows:
        name = key_fn(row)
        counts[name] = counts.get(name, 0) + 1
    return counts


def hit_rate_table(rows, key_fn, order):
    """풀 수 있는 타겟(hit + missed)을 묶어 묶음별 적중률을 냅니다."""
    table = []
    for name in order:
        members = [r for r in rows if key_fn(r) == name]
        if not members:
            continue
        hits = sum(1 for r in members if r['category'] == 'hit')
        table.append({'bin': name, 'n': len(members), 'hits': hits,
                      'hit_rate': round(hits / len(members), 4)})
    return table


def summarize(rows, all_programs, threshold):
    total = len(rows)
    hit = [r for r in rows if r['category'] == 'hit']
    missed = [r for r in rows if r['category'] == 'missed']
    unwinnable = [r for r in rows if r['category'] == 'unwinnable']
    winnable = hit + missed

    summary = {
        'targets': total, 'threshold': threshold,
        'hit': len(hit), 'missed': len(missed), 'unwinnable': len(unwinnable),
        'top1_success': round(len(hit) / total, 4) if total else None,
        'oracle': round(len(winnable) / total, 4) if total else None,
        'hit_rate_among_winnable': round(len(hit) / len(winnable), 4) if winnable else None,
    }
    if not missed:
        return summary

    rank_order = [name for _, _, name in RANK_BINS]
    good_order = [name for _, _, name in GOOD_BINS]
    rmsd_order = [name for _, _, name in RMSD_BINS]

    # ① 얼마나 아깝게 놓쳤나
    summary['missed_first_good_rank'] = count_by(
        missed, lambda r: int_bin(r['first_good_rank'], RANK_BINS), rank_order)
    summary['missed_first_good_rank_median'] = statistics.median(
        r['first_good_rank'] for r in missed)
    # ② 좋은 포즈가 몇 개였나
    summary['missed_n_good'] = count_by(
        missed, lambda r: int_bin(r['n_good'], GOOD_BINS), good_order)
    summary['missed_n_good_median'] = statistics.median(r['n_good'] for r in missed)
    # 무작위로 찍었다면 이 타겟들에서 맞힐 확률 — "원래 얼마나 어려운 타겟인가"
    summary['missed_mean_good_fraction'] = round(
        statistics.fmean(r['good_fraction'] for r in missed), 4)
    summary['hit_mean_good_fraction'] = round(
        statistics.fmean(r['good_fraction'] for r in hit), 4) if hit else None
    # ③ 고른 포즈가 얼마나 틀렸나
    summary['missed_picked_rmsd'] = count_by(
        missed, lambda r: real_bin(r['picked_rmsd'], RMSD_BINS), rmsd_order)
    # ④ 프로그램을 틀렸나, 프로그램 안에서 포즈를 틀렸나
    in_program = sum(1 for r in missed if r['picked_program_has_good'])
    summary['missed_wrong_pose_in_right_program'] = in_program
    summary['missed_wrong_program'] = len(missed) - in_program
    summary['missed_picked_program'] = count_by(
        missed, lambda r: r['picked_program'], all_programs)
    summary['missed_targets_where_program_had_good'] = {
        name: sum(1 for r in missed if r.get(f'good_{name}', 0) > 0)
        for name in all_programs}
    # ⑤ 풀 수 있는 타겟에서, 좋은 포즈 수에 따른 적중률
    summary['hit_rate_by_n_good'] = hit_rate_table(
        winnable, lambda r: int_bin(r['n_good'], GOOD_BINS), good_order)
    # ⑥ 리간드 크기에 따른 적중률 (크기를 읽은 경우만)
    sized = [r for r in winnable if r.get('ligand_atoms') not in ('', None)]
    if len(sized) >= 9:
        values = sorted(r['ligand_atoms'] for r in sized)
        low, high = values[len(values) // 3], values[2 * len(values) // 3]
        names = [f'작음 (~{low}원자)', f'중간 ({low + 1}~{high})', f'큼 ({high + 1}~)']

        def size_bin(row):
            atoms = row['ligand_atoms']
            return names[0] if atoms <= low else (names[1] if atoms <= high else names[2])
        summary['hit_rate_by_ligand_size'] = hit_rate_table(sized, size_bin, names)
    return summary


# ────────────────────────────────────────────────────────────────────────────
# --pairs : 포즈가 두 무리로 갈린 타겟에서 좋은 포즈와 틀린 포즈를 짝지어 비교
# ────────────────────────────────────────────────────────────────────────────
#
# 왜 이 비교인가. 놓친 타겟을 나눠 보니 성격이 다른 두 무리였습니다.
#   못 알아봄 28개  좋은 포즈 평균 5.6개 · 낸 프로그램 1.6개 · 최선 1.24Å
#   아깝게   23개  좋은 포즈 평균 41.2개 · 낸 프로그램 3.3개 · 최선 0.52Å
# "아깝게" 쪽은 어려운 타겟이 아닙니다. 좋은 포즈가 크고 뚜렷한 무리를 이루는데,
# 나머지가 다른 답으로 더 크게 뭉쳐서 틀린 쪽이 다수가 된 타겟입니다. 거기서는
# 문제가 "100개를 줄 세우기"가 아니라 **"두 무리 중 어느 쪽이 맞는가"** 입니다.
#
# 그래서 묻습니다: 그 판단에 쓸 정보가 **지금 가진 피처 안에 이미 있는가?**
# 타겟마다 (모델이 가장 높이 올린 좋은 포즈, 가장 높이 올린 틀린 포즈)를 짝지어,
# 피처별로 "좋은 쪽이 더 유리한 값이었던 타겟 수"를 셉니다.
#   놓친 타겟에서 비율이 높은 피처 = 정답 쪽을 가리켰는데 모델이 따르지 않은 정보
#   어떤 피처도 높지 않음         = 지금 입력으로는 이 타겟들을 가를 수 없음
# 대조군(좋은 포즈가 절반 이하였는데 **맞힌** 타겟)을 같이 봐야 그 경향이 실패
# 타겟만의 것인지, 원래 그런 것인지 구분됩니다.
#
# "유리한 값"의 방향(클수록 좋은가 작을수록 좋은가)은 평가가 **train 에서** 정해
# eval_report.json 에 적어 둔 것을 그대로 씁니다. 여기서 val 라벨로 방향을 다시
# 정하면 그 자체가 답을 보고 고르는 일이 됩니다.

def read_global_features(work_dir, pose_ids):
    """({pose_id: [값, ...]}, 열 이름, 실패 이유). 캐시의 global feature 원값입니다."""
    feature_dir = work_dir / 'out' / FEATURE_STAGE
    try:
        import numpy as np
        spec = json.loads((feature_dir / 'graph_spec.json').read_text(encoding='utf-8'))
        names = list(spec.get('global_feature_columns') or [])
        reader = load_src_module('pose_cache').CacheReader(feature_dir)
    except Exception as exc:
        return {}, [], f'{type(exc).__name__}: {exc}'
    values = {}
    try:
        for pose_id in pose_ids:
            try:
                record = reader.get(pose_id)
            except KeyError:
                continue
            values[pose_id] = [float(v) for v in np.asarray(record['global'], dtype=float)]
    finally:
        reader.close()
    return values, names, None


def binomial_two_sided(k, n):
    """동전 던지기(p=0.5)에서 k/n 만큼 치우칠 양측 확률. 정확 계산입니다."""
    if not n:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def build_pairs(rows, near_rank):
    """(아깝게 놓친 타겟의 짝, 대조군의 짝). 짝 = 좋은 포즈 하나와 틀린 포즈 하나."""
    def pair(row, good_tag, wrong_tag):
        return {'system_id': row['system_id'],
                'good_pose': row[f'_{good_tag}_pose_id'] if good_tag else row['picked_pose_id'],
                'good_program': (row[f'_{good_tag}_program'] if good_tag
                                 else row['picked_program']),
                'good_score': (row[f'_{good_tag}_score'] if good_tag
                               else row['_picked_score']),
                'wrong_pose': (row[f'_{wrong_tag}_pose_id'] if wrong_tag
                               else row['picked_pose_id']),
                'wrong_program': (row[f'_{wrong_tag}_program'] if wrong_tag
                                  else row['picked_program']),
                'wrong_score': (row[f'_{wrong_tag}_score'] if wrong_tag
                                else row['_picked_score']),
                'score_std': row['_score_std']}
    # 아깝게 놓침: 1등이 틀린 포즈, 좋은 포즈는 near_rank 등 안
    near = [pair(r, 'first_good', None) for r in rows
            if r['category'] == 'missed' and r['first_good_rank'] <= near_rank]
    # 대조군: 좋은 포즈가 절반 이하(= 다수결로는 못 맞힘)였는데 1등을 맞게 고른 타겟
    control = [pair(r, None, 'first_bad') for r in rows
               if r['category'] == 'hit' and r['good_fraction'] <= 0.5
               and r['_first_bad_pose_id']]
    return near, control


def compare_features(pairs, values, names, directions):
    table = []
    for index, name in enumerate(names):
        direction = directions.get(name)
        better = worse = ties = 0
        for item in pairs:
            good, wrong = values.get(item['good_pose']), values.get(item['wrong_pose'])
            if good is None or wrong is None:
                continue
            a, b = good[index], wrong[index]
            if not (math.isfinite(a) and math.isfinite(b)):
                continue
            if a == b:
                ties += 1
            elif (a > b) == ((direction or 1) > 0):
                better += 1
            else:
                worse += 1
        decided = better + worse
        p_value = binomial_two_sided(better, decided)
        table.append({'feature': name, 'direction': direction,
                      'good_better': better, 'wrong_better': worse, 'ties': ties,
                      'share': round(better / decided, 4) if decided else None,
                      'p_two_sided': round(p_value, 4) if p_value is not None else None})
    return table


def score_gap_summary(pairs):
    """두 포즈의 모델 점수 차이를 그 타겟의 점수 표준편차로 나눈 값의 분포."""
    gaps = sorted(abs(p['wrong_score'] - p['good_score']) / p['score_std']
                  for p in pairs if p['score_std'] and p['good_score'] is not None)
    if not gaps:
        return None
    bins = {'0.1 미만': 0, '0.1~0.25': 0, '0.25~0.5': 0, '0.5 이상': 0}
    for gap in gaps:
        name = ('0.1 미만' if gap < 0.1 else '0.1~0.25' if gap < 0.25
                else '0.25~0.5' if gap < 0.5 else '0.5 이상')
        bins[name] += 1
    return {'n': len(gaps), 'median': round(statistics.median(gaps), 4), 'bins': bins}


def program_matchups(pairs):
    counts = {}
    for item in pairs:
        key = f'{item["wrong_program"]} -> {item["good_program"]}'
        counts[key] = counts.get(key, 0) + 1
    same = sum(1 for p in pairs if p['wrong_program'] == p['good_program'])
    return {'same_program': same, 'different_program': len(pairs) - same,
            'matchups': dict(sorted(counts.items(), key=lambda kv: -kv[1]))}


def analyze_pairs(rows, work_dir, report, near_rank):
    near, control = build_pairs(rows, near_rank)
    result = {'near_rank': near_rank, 'near_misses': len(near), 'controls': len(control),
              'near_score_gap': score_gap_summary(near),
              'control_score_gap': score_gap_summary(control),
              'near_programs': program_matchups(near),
              'control_programs': program_matchups(control)}
    wanted = {p[key] for p in near + control for key in ('good_pose', 'wrong_pose')}
    values, names, note = read_global_features(work_dir, sorted(wanted))
    result['feature_note'] = note
    if not note:
        directions = {info['column']: info.get('direction')
                      for info in (report.get('scorers') or {}).values()
                      if info.get('kind') == 'baseline' and info.get('column')}
        result['directions_from'] = 'eval_report.json (train 에서 정한 부호)'
        result['features_without_direction'] = [n for n in names if n not in directions]
        result['near_features'] = compare_features(near, values, names, directions)
        result['control_features'] = compare_features(control, values, names, directions)
    return result


def print_pairs(result):
    print('-' * 78, flush=True)
    print('[--pairs] 좋은 포즈와 틀린 포즈를 짝지어 비교', flush=True)
    print(f'  아깝게 놓침 {result["near_misses"]:>3}개 : 틀리게 고른 1등  vs  좋은 포즈 중 '
          f'최고 순위(2~{result["near_rank"]}등)', flush=True)
    print(f'  대조군     {result["controls"]:>3}개 : 맞게 고른 1등    vs  틀린 포즈 중 '
          f'최고 순위   (좋은 포즈가 절반 이하였는데 맞힌 타겟)', flush=True)

    for title, key in (('아깝게 놓침', 'near_score_gap'), ('대조군', 'control_score_gap')):
        gap = result.get(key)
        if gap:
            bins = ' · '.join(f'{k} {v}' for k, v in gap['bins'].items())
            print(f'  ⑦ 두 포즈의 점수 차 / 타겟 내 점수 표준편차 — {title}: '
                  f'중앙값 {gap["median"]:.2f}  ({bins})', flush=True)
    print('     -> 0.1 미만이 많으면 종이 한 장 차이로 갈린 것입니다', flush=True)

    for title, key in (('아깝게 놓침', 'near_programs'), ('대조군', 'control_programs')):
        prog = result[key]
        top = ' · '.join(f'{k} {v}' for k, v in list(prog['matchups'].items())[:6])
        print(f'  ⑧ 프로그램 조합(틀린 쪽 -> 좋은 쪽) — {title}: 같은 프로그램 '
              f'{prog["same_program"]} / 다른 프로그램 {prog["different_program"]}', flush=True)
        print(f'       {top}', flush=True)

    if result.get('feature_note'):
        print(f'  (피처 비교는 건너뜁니다 — 캐시를 읽지 못했습니다: {result["feature_note"]})',
              flush=True)
        return
    control = {row['feature']: row for row in result['control_features']}
    print('  ⑨ 피처별로 "좋은 포즈 쪽이 더 유리한 값이었던 타겟 수"', flush=True)
    print(f'    {"피처":<22}{"방향":>4}   {"아깝게 놓침":<26}{"대조군":<22}', flush=True)
    ordered = sorted(result['near_features'], key=lambda r: -(r['share'] or 0))
    for row in ordered:
        other = control.get(row['feature'], {})

        def cell(entry):
            decided = (entry.get('good_better') or 0) + (entry.get('wrong_better') or 0)
            if not decided:
                return '비교 불가 (전부 동점)'
            return (f'{entry["good_better"]:>3}/{decided:<3} '
                    f'{100 * entry["share"]:5.1f}%  p={entry["p_two_sided"]:.2f}')
        mark = {1: ' +', -1: ' -'}.get(row['direction'], ' ?')
        print(f'    {row["feature"]:<22}{mark:>4}   {cell(row):<26}{cell(other):<22}',
              flush=True)
    print('     -> 아깝게 놓침에서 비율이 높은 피처 = 정답 쪽을 가리켰는데 모델이 따르지 '
          '않은 정보', flush=True)
    print('     -> 대조군에서만 높은 피처 = 모델이 이미 쓰고 있는 정보', flush=True)
    print('     -> 피처 18개를 한꺼번에 보므로 p<0.05 가 하나쯤은 우연으로 나옵니다. '
          '여러 피처가 같은 방향일 때만 믿으세요', flush=True)
    if result.get('features_without_direction'):
        print(f'     (방향을 모르는 피처는 "클수록 좋다"로 봤습니다: '
              f'{", ".join(result["features_without_direction"])})', flush=True)


# ────────────────────────────────────────────────────────────────────────────
# 화면 출력
# ────────────────────────────────────────────────────────────────────────────

def print_counts(title, counts, total):
    print(f'  {title}', flush=True)
    for name, count in counts.items():
        if not count:
            continue
        bar = '#' * round(30 * count / max(total, 1))
        print(f'    {name:<12}{count:>5}  {100 * count / max(total, 1):5.1f}%  {bar}',
              flush=True)


def print_hit_table(title, table):
    print(f'  {title}', flush=True)
    for entry in table:
        print(f'    {entry["bin"]:<16} 타겟 {entry["n"]:>4} · 적중 {entry["hits"]:>4} '
              f'· 적중률 {100 * entry["hit_rate"]:5.1f}%', flush=True)


def print_summary(summary):
    total = summary['targets']
    print(f'  타겟 {total:,}개', flush=True)
    for key, name in (('hit', '맞힘'), ('missed', '놓침'), ('unwinnable', '풀 수 없음')):
        print(f'    {name:<10}{summary[key]:>5}  {100 * summary[key] / max(total, 1):5.1f}%',
              flush=True)
    print(f'    Top-1 {summary["top1_success"]} · 상한 {summary["oracle"]} · '
          f'풀 수 있는 타겟 중 적중률 {summary["hit_rate_among_winnable"]}', flush=True)
    missed = summary['missed']
    if not missed:
        print('  놓친 타겟이 없습니다.', flush=True)
        return
    print('-' * 78, flush=True)
    print(f'[놓친 타겟 {missed}개]', flush=True)
    print_counts('① 좋은 포즈 중 가장 높이 올린 것이 몇 등이었나 '
                 f'(중앙값 {summary["missed_first_good_rank_median"]:g}등)',
                 summary['missed_first_good_rank'], missed)
    print('     -> 위쪽(2~5등)에 몰리면 "아깝게 밀림", 아래쪽이면 "못 알아봄"', flush=True)
    print_counts(f'② 좋은 포즈가 몇 개였나 (중앙값 {summary["missed_n_good_median"]:g}개)',
                 summary['missed_n_good'], missed)
    print(f'     -> 무작위로 찍었을 때 맞힐 확률: 놓친 타겟 평균 '
          f'{100 * summary["missed_mean_good_fraction"]:.1f}% / 맞힌 타겟 평균 '
          f'{100 * (summary["hit_mean_good_fraction"] or 0):.1f}%', flush=True)
    print_counts('③ 고른 포즈가 얼마나 틀렸나', summary['missed_picked_rmsd'], missed)
    print('  ④ 프로그램을 틀렸나, 프로그램 안에서 포즈를 틀렸나', flush=True)
    print(f'    고른 프로그램 안에 좋은 포즈가 있었음  '
          f'{summary["missed_wrong_pose_in_right_program"]:>4}  (포즈를 틀림)', flush=True)
    print(f'    고른 프로그램에는 좋은 포즈가 없었음   '
          f'{summary["missed_wrong_program"]:>4}  (프로그램부터 틀림)', flush=True)
    picked = ' '.join(f'{k} {v}' for k, v in summary['missed_picked_program'].items())
    had = ' '.join(f'{k} {v}'
                   for k, v in summary['missed_targets_where_program_had_good'].items())
    print(f'    모델이 고른 프로그램          {picked}', flush=True)
    print(f'    좋은 포즈를 갖고 있던 프로그램  {had}  (타겟 수, 중복 가능)', flush=True)
    print('-' * 78, flush=True)
    print('[풀 수 있는 타겟 전체에서]', flush=True)
    print_hit_table('⑤ 좋은 포즈 수에 따른 적중률', summary['hit_rate_by_n_good'])
    if summary.get('hit_rate_by_ligand_size'):
        print_hit_table('⑥ 리간드 크기에 따른 적중률', summary['hit_rate_by_ligand_size'])


# ────────────────────────────────────────────────────────────────────────────
# 본 실행
# ────────────────────────────────────────────────────────────────────────────

def run(args):
    global _WRITE_ROOT
    work_dir = Path(os.path.abspath(args.work_dir))
    _WRITE_ROOT = work_dir
    eval_dir = work_dir / 'out' / EVAL_STAGE

    report_path = eval_dir / 'eval_report.json'
    if not report_path.is_file():
        raise FileNotFoundError(f'평가 기록이 없습니다: {report_path}')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    split = report.get('split')
    # 예측 파일 이름은 <split>_predictions_* 입니다. 2026-11-26 이전 산출물은 split 과
    # 무관하게 test_predictions_* 이므로, 없으면 아래에서 그쪽으로 되짚습니다.
    # 어느 split 의 예측인지는 eval_report.json 이 알고 있으므로 여기서 확인합니다.
    if split == 'test' and not args.allow_test:
        raise RuntimeError(
            '마지막 평가가 test 입니다. test 의 실패를 들여다보면 그 결과로 모델을 '
            '고치게 되어 test 가 블라인드가 아니게 됩니다. val 로 다시 평가한 뒤 '
            '돌리세요. (정말 필요하면 --allow-test)')
    if args.scorer not in (report.get('scorers') or {}):
        known = ', '.join(sorted(report.get('scorers') or {}))
        raise KeyError(f'마지막 평가에 {args.scorer} 가 없습니다. 있는 것: {known}')

    prediction_path = eval_dir / f'{split}_predictions_{args.scorer}.csv'
    if not prediction_path.is_file():
        legacy = eval_dir / f'test_predictions_{args.scorer}.csv'
        if legacy.is_file():
            # 2026-11-26 이전 산출물. 그때는 split 과 무관하게 이 이름이었습니다.
            prediction_path = legacy
    if not prediction_path.is_file():
        raise FileNotFoundError(
            f'포즈별 예측이 없습니다: {prediction_path}\n'
            f'  기준선은 평가를 --predictions-for-baselines 로 돌려야 남습니다.')
    split_csv = work_dir / 'out' / SPLIT_STAGE / f'{split}.csv'
    if not split_csv.is_file():
        raise FileNotFoundError(f'split CSV 가 없습니다: {split_csv}')

    print('=' * 78, flush=True)
    print(f'실패 분석 — {args.scorer} · {split} 셋 · 기준 {args.threshold:g}Å', flush=True)
    print('=' * 78, flush=True)
    info = report['scorers'][args.scorer]
    print(f'  채점자 종류 {info.get("kind")}'
          + (f' · 학습 epoch {info.get("epoch")}' if info.get('epoch') else ''), flush=True)

    groups = read_predictions(prediction_path)
    programs = read_pose_programs(split_csv)
    unknown = sum(1 for poses in groups.values() for p in poses
                  if p['pose_id'] not in programs)
    if unknown:
        # 예측과 split CSV 가 서로 다른 split 이면 여기서 드러납니다.
        raise RuntimeError(
            f'예측의 포즈 {unknown:,}개가 {split_csv.name} 에 없습니다. 예측 파일과 '
            f'eval_report.json 이 서로 다른 평가에서 나온 것 같습니다. 평가를 다시 돌리세요.')
    all_programs = sorted({programs[p['pose_id']] for poses in groups.values()
                           for p in poses})

    rows = [analyze_target(system_id, poses, programs, args.threshold, all_programs)
            for system_id, poses in sorted(groups.items())]

    note = None
    if not args.no_ligand_size:
        sizes, note = read_ligand_sizes(
            work_dir, {r['system_id']: r['picked_pose_id'] for r in rows})
        for row in rows:
            row['ligand_atoms'] = sizes.get(row['system_id'], '')
        if note:
            print(f'  (리간드 크기는 건너뜁니다 — 캐시를 읽지 못했습니다: {note})', flush=True)

    summary = summarize(rows, all_programs, args.threshold)
    print_summary(summary)

    pairs = None
    if args.pairs:
        pairs = analyze_pairs(rows, work_dir, report, args.near_rank)
        print_pairs(pairs)

    out_dir = _guard_write(work_dir / 'out' / OUT_NAME)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{args.scorer}_{split}'
    fields = (['system_id', 'category', 'n_poses', 'n_good', 'good_fraction',
               'first_good_rank', 'picked_program', 'picked_rmsd',
               'picked_program_has_good', 'programs_with_good', 'best_rmsd',
               'best_program', 'best_pose_rank']
              + [f'good_{name}' for name in all_programs]
              + ['ligand_atoms', 'picked_pose_id'])
    # 놓친 타겟을 맨 위에, 그 안에서는 "가장 못 알아본" 순서로 둡니다.
    order = {'missed': 0, 'unwinnable': 1, 'hit': 2}
    rows.sort(key=lambda r: (order[r['category']],
                             -(r['first_good_rank'] or 0), r['system_id']))
    write_csv(out_dir / f'{stem}_targets.csv', rows, fields)
    write_json(out_dir / f'{stem}_summary.json', {
        'version': VERSION, 'run_utc': datetime.now(timezone.utc).isoformat(),
        'scorer': args.scorer, 'split': split, 'scorer_info': info,
        'programs': all_programs, 'ligand_size_note': note,
        'gt_used': 'sc_rmsd 를 채점에만 썼습니다. 새 점수는 내지 않았습니다.',
        'summary': summary, 'pairs': pairs})
    print('=' * 78, flush=True)
    print(f'산출물: {out_dir}', flush=True)
    print(f'  {stem}_targets.csv   타겟마다 한 줄 (놓친 타겟이 위)', flush=True)
    print(f'  {stem}_summary.json  위 요약', flush=True)
    print('=' * 78, flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument('--scorer', default='gat_recipe',
                        help='분석할 채점자. 마지막 평가에 포함돼 있어야 합니다.')
    parser.add_argument('--threshold', type=float, default=2.0,
                        help='좋은 포즈의 기준(Å). 평가 기준과 같은 2.0 이 기본입니다.')
    parser.add_argument('--no-ligand-size', action='store_true',
                        help='캐시에서 리간드 원자 수를 읽지 않습니다.')
    parser.add_argument('--pairs', action='store_true',
                        help='아깝게 놓친 타겟에서 좋은 포즈와 틀린 포즈를 짝지어 '
                             'global feature·점수 차·프로그램 조합을 비교합니다.')
    parser.add_argument('--near-rank', type=int, default=5,
                        help='"아깝게 놓침"으로 볼 좋은 포즈의 최고 순위 상한 (기본 5).')
    parser.add_argument('--allow-test', action='store_true',
                        help='test 에 대해서도 돌립니다. test 는 봉인 대상이므로 '
                             '모델을 더 고치지 않기로 한 뒤에만 쓰세요.')
    return run(parser.parse_args())


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
