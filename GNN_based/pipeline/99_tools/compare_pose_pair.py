#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""포즈 짝 비교 — 아깝게 놓친 타겟에서 **두 포즈가 실제로 어떻게 다른가**.

무엇을 가르려는가. 실패 분석(analyze_failures.py)에서 아깝게 놓친 타겟 23개는
이런 모양이었습니다.
  - 고른 포즈는 3~5Å 틀렸고, 바로 다음 순위에 0.3Å 짜리 포즈가 있었다
  - 그런데 두 포즈는 같은 예측 프로그램, 같은 global feature 값, 거의 같은 모델 점수
  - 그리고 그 타겟의 74% 가 단백질 사슬 2개 이상 (맞힌 타겟은 17%)

구조는 크게 다른데 모델이 보는 정보로는 같다 — 설명이 둘 있고, 대책이 정반대입니다.
  (가) **대칭으로 동등한 배치.** 사슬 A 쪽 자리와 사슬 B 쪽 자리는 물리적으로 같은
       자리인데, 라벨(sc_rmsd)이 한쪽만 정답으로 쳤다.  -> 라벨·평가 기준의 문제
  (나) **실제로 다른 결합 방식.** 우리 입력이 그 차이를 담지 못한다.
                                                   -> 사슬 경계면 정보를 담는 피처의 문제

가르는 방법은 좌표를 직접 겹쳐 보는 것뿐입니다. 타겟마다 두 포즈를
  ① 사슬을 그대로 대응시켜 단백질을 겹친 뒤 리간드 거리
  ② 서열이 같은 사슬끼리 **바꿔** 대응시켜 겹친 뒤 리간드 거리
로 재고, 리간드가 어느 사슬과 닿는지도 셉니다.
  ②에서 거리가 0 근처로 떨어지면 (가), 그대로면 (나) 입니다.
  ①부터 0 근처면 두 포즈가 사실상 같은 구조인데 라벨만 크게 다른 것입니다.

리간드 거리는 두 가지로 냅니다.
  이름 기준   원자 이름이 같은 것끼리 짝지은 RMSD. 두 포즈의 원자 이름 체계가 같을
              때(대개 같은 프로그램)만 계산됩니다. 리간드 사본이 여러 개면 사본
              순서를 바꿔 본 것 중 가장 작은 값입니다.
  최근접 기준 같은 원소 중 가장 가까운 원자까지의 거리로 만든 RMSD. 원자 이름과
              무관하게 항상 계산되지만, 길쭉한 리간드가 뒤집힌 경우를 작게 봅니다.
              그래서 판정은 이름 기준을 우선하고, 없을 때만 이것을 씁니다(표에 ~ 표시).

이 스크립트는 **아무 점수도 내지 않고 아무것도 학습하지 않습니다.** 정답 구조도 읽지
않습니다 — 예측 포즈 두 개를 서로 비교할 뿐입니다. sc_rmsd 는 표에 옮겨 적기만 합니다.

입력 (읽기 전용):
    out/evaluate_ranking/eval_report.json, <split>_predictions_<채점자>.csv
    out/analyze_failures/<채점자>_<split>_targets.csv
    out/prepare_splits/<split>.csv          포즈의 cif 경로와 예측 프로그램
산출물: out/analyze_failures/
    <채점자>_<split>_pose_pairs.csv         타겟마다 한 줄
    <채점자>_<split>_pose_pairs.json        판정 집계

gemmi 가 필요합니다. 전처리(Step 2)를 돌린 환경의 파이썬으로 실행하세요.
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
import itertools
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'compare_pose_pair_1.0.0'
OUT_NAME = 'analyze_failures'
EVAL_STAGE = 'evaluate_ranking'
SPLIT_STAGE = 'prepare_splits'
DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))

# src/graph_builder.py 의 LIGAND_NAME_PATTERN 과 같은 규칙입니다(af3 LIG_B, bt2 LIG1,
# of3 LIG0, pt2 L01). 그 모듈은 rdkit 까지 불러오므로 여기서는 규칙만 옮겨 둡니다.
LIGAND_NAME_PATTERN = re.compile(r'^(?:LIG|UNL|UNK|MOL|DRG)[0-9A-Z_]*$|^L[0-9]+$')
WATER_NAMES = {'HOH', 'WAT', 'DOD', 'H2O'}
MIN_PROTEIN_RESIDUES = 20
MAX_PERMUTATIONS = 24
SAME_POSE_RMSD = 1.0         # 이보다 작으면 "같은 자리"로 봅니다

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


# ────────────────────────────────────────────────────────────────────────────
# 구조 읽기
# ────────────────────────────────────────────────────────────────────────────

def parse_pose(cif_path):
    """cif 하나를 비교에 필요한 것만 남겨 읽습니다.

    돌려주는 값:
      chains   {사슬 이름: {'ca': {잔기번호: xyz}, 'names': {잔기번호: 잔기명},
                           'heavy': [[x,y,z], ...]}}   단백질 사슬만
      ligands  [{'chain', 'name', 'atoms': [(원자 이름, 원소, xyz), ...]}, ...]  사본마다
      ligand_rule  리간드를 어떤 규칙으로 찾았는지
    """
    import gemmi
    import numpy as np

    structure = gemmi.read_structure(str(cif_path))
    model = structure[0]
    chains, named, others = {}, [], []
    for chain in model:
        ca, names, heavy = {}, {}, []
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            atoms = [(a.name, a.element.name, [a.pos.x, a.pos.y, a.pos.z])
                     for a in residue if a.element.name not in ('H', 'D')]
            if info.is_amino_acid():
                number = residue.seqid.num
                for name, _, xyz in atoms:
                    heavy.append(xyz)
                    if name == 'CA':
                        ca[number] = xyz
                        names[number] = residue.name
                continue
            if residue.name in WATER_NAMES or not atoms:
                continue
            record = {'chain': chain.name, 'name': residue.name, 'atoms': atoms}
            (named if LIGAND_NAME_PATTERN.match(residue.name) else others).append(record)
        if len(ca) >= MIN_PROTEIN_RESIDUES:
            entry = chains.setdefault(chain.name, {'ca': {}, 'names': {}, 'heavy': []})
            entry['ca'].update(ca)
            entry['names'].update(names)
            entry['heavy'].extend(heavy)
    if named:
        ligands, rule = named, 'name'
    else:
        # 이름 규칙에 안 걸리면 "아미노산도 물도 아닌, 원자 6개 이상인 잔기"로 물러섭니다.
        ligands, rule = [r for r in others if len(r['atoms']) >= 6], 'non_polymer'
    for entry in chains.values():
        entry['heavy'] = np.asarray(entry['heavy'], dtype=float).reshape(-1, 3)
    return {'chains': chains, 'ligands': ligands, 'ligand_rule': rule}


# ────────────────────────────────────────────────────────────────────────────
# 기하
# ────────────────────────────────────────────────────────────────────────────

def kabsch(moving, fixed):
    """moving 을 fixed 에 겹치는 회전·이동과 겹친 뒤의 RMSD. (R, t, rmsd)"""
    import numpy as np
    moving, fixed = np.asarray(moving, float), np.asarray(fixed, float)
    center_m, center_f = moving.mean(axis=0), fixed.mean(axis=0)
    covariance = (moving - center_m).T @ (fixed - center_f)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(u @ vt)) or 1.0
    rotation = u @ np.diag([1.0, 1.0, sign]) @ vt
    moved = (moving - center_m) @ rotation + center_f
    rmsd = float(np.sqrt(((moved - fixed) ** 2).sum(axis=1).mean()))
    return rotation, (center_m, center_f), rmsd


def transform(coords, rotation, centers):
    import numpy as np
    return (np.asarray(coords, float) - centers[0]) @ rotation + centers[1]


def equivalent_chain_groups(chains):
    """서열이 사실상 같은 사슬끼리 묶습니다. [[A, B], [C]] 처럼 돌려줍니다."""
    names = list(chains)
    groups = []
    for name in names:
        for group in groups:
            first = chains[group[0]]
            shared = set(first['names']) & set(chains[name]['names'])
            smaller = min(len(first['names']), len(chains[name]['names']))
            if not shared or len(shared) < 0.8 * smaller:
                continue
            same = sum(1 for n in shared if first['names'][n] == chains[name]['names'][n])
            if same >= 0.9 * len(shared):
                group.append(name)
                break
        else:
            groups.append([name])
    return groups


def chain_mappings(groups):
    """고정 쪽 사슬 -> 움직이는 쪽 사슬 대응들. 첫 번째가 항상 "그대로" 입니다."""
    per_group = [list(itertools.permutations(group)) for group in groups]
    mappings = []
    for combo in itertools.product(*per_group):
        mapping = {}
        for group, permuted in zip(groups, combo):
            mapping.update(dict(zip(group, permuted)))
        mappings.append(mapping)
        if len(mappings) >= MAX_PERMUTATIONS:
            break
    return mappings


def paired_ca(moving, fixed, mapping):
    """대응에 따라 양쪽에 다 있는 CA 를 짝지어 좌표 두 벌로 돌려줍니다."""
    a, b = [], []
    for fixed_chain, moving_chain in mapping.items():
        if fixed_chain not in fixed['chains'] or moving_chain not in moving['chains']:
            continue
        fixed_ca, moving_ca = fixed['chains'][fixed_chain]['ca'], moving['chains'][moving_chain]['ca']
        for number in sorted(set(fixed_ca) & set(moving_ca)):
            a.append(moving_ca[number])
            b.append(fixed_ca[number])
    return a, b


def ligand_rmsd_by_name(moving_ligands, fixed_ligands, rotation, centers):
    """원자 이름으로 짝지은 RMSD. 사본 순서를 바꿔 본 것 중 최소. 짝이 안 맞으면 None."""
    import numpy as np
    if len(moving_ligands) != len(fixed_ligands) or not fixed_ligands:
        return None
    if len(fixed_ligands) > 4:
        return None                                   # 순열이 너무 많아집니다
    fixed_maps = [{name: xyz for name, _, xyz in lig['atoms']} for lig in fixed_ligands]
    moving_maps = [{name: xyz for name, _, xyz in lig['atoms']} for lig in moving_ligands]
    best = None
    for order in itertools.permutations(range(len(moving_maps))):
        squared, count, ok = 0.0, 0, True
        for fixed_map, index in zip(fixed_maps, order):
            moving_map = moving_maps[index]
            if set(fixed_map) != set(moving_map):
                ok = False
                break
            names = sorted(fixed_map)
            moved = transform([moving_map[n] for n in names], rotation, centers)
            target = np.asarray([fixed_map[n] for n in names], float)
            squared += float(((moved - target) ** 2).sum())
            count += len(names)
        if ok and count:
            value = (squared / count) ** 0.5
            best = value if best is None else min(best, value)
    return best


def ligand_rmsd_nearest(moving_ligands, fixed_ligands, rotation, centers):
    """같은 원소 중 가장 가까운 원자까지의 거리로 만든 RMSD(양방향 평균)."""
    import numpy as np

    def collect(ligands, move):
        by_element = {}
        for lig in ligands:
            for _, element, xyz in lig['atoms']:
                by_element.setdefault(element, []).append(xyz)
        return {e: (transform(v, rotation, centers) if move else np.asarray(v, float))
                for e, v in by_element.items()}
    moving, fixed = collect(moving_ligands, True), collect(fixed_ligands, False)
    squared = []
    for element in set(moving) & set(fixed):
        distance = np.linalg.norm(moving[element][:, None, :] - fixed[element][None, :, :],
                                  axis=-1)
        squared.extend((distance.min(axis=1) ** 2).tolist())
        squared.extend((distance.min(axis=0) ** 2).tolist())
    return float(np.sqrt(np.mean(squared))) if squared else None


def contact_counts(pose, cutoff):
    """사슬마다 리간드에서 cutoff Å 안에 있는 단백질 원자 수."""
    import numpy as np
    ligand = np.asarray([xyz for lig in pose['ligands'] for _, _, xyz in lig['atoms']], float)
    counts = {}
    if not len(ligand):
        return counts
    for name, chain in pose['chains'].items():
        if not len(chain['heavy']):
            counts[name] = 0
            continue
        distance = np.linalg.norm(chain['heavy'][:, None, :] - ligand[None, :, :], axis=-1)
        counts[name] = int((distance.min(axis=1) <= cutoff).sum())
    return counts


def describe_contacts(counts):
    total = sum(counts.values())
    if not total:
        return '접촉 없음', '없음'
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    text = ' '.join(f'{name}:{count}' for name, count in ranked if count)
    second = ranked[1][1] if len(ranked) > 1 else 0
    return text, ('경계면' if second >= 0.2 * total else f'{ranked[0][0]} 단독')


def compare_pair(wrong, good, cutoff=4.5):
    """틀린 포즈(wrong)를 좋은 포즈(good)에 겹쳐 두 대응 방식으로 리간드 거리를 냅니다."""
    groups = equivalent_chain_groups(good['chains'])
    mappings = chain_mappings(groups)
    results = []
    for mapping in mappings:
        moving_ca, fixed_ca = paired_ca(wrong, good, mapping)
        if len(moving_ca) < 10:
            continue
        rotation, centers, protein_rmsd = kabsch(moving_ca, fixed_ca)
        results.append({
            'identity': all(k == v for k, v in mapping.items()),
            'mapping': ' '.join(f'{v}>{k}' for k, v in mapping.items() if k != v) or '그대로',
            'protein_rmsd': protein_rmsd, 'n_ca': len(moving_ca),
            'by_name': ligand_rmsd_by_name(wrong['ligands'], good['ligands'], rotation, centers),
            'nearest': ligand_rmsd_nearest(wrong['ligands'], good['ligands'], rotation, centers)})

    def distance(result):
        return result['by_name'] if result['by_name'] is not None else result['nearest']

    same = next((r for r in results if r['identity']), None)
    swapped = [r for r in results if not r['identity'] and distance(r) is not None]
    best_swap = min(swapped, key=distance) if swapped else None

    good_text, good_kind = describe_contacts(contact_counts(good, cutoff))
    wrong_text, wrong_kind = describe_contacts(contact_counts(wrong, cutoff))
    row = {
        'n_protein_chains': len(good['chains']),
        'equivalent_chains': ' | '.join('='.join(g) for g in groups if len(g) > 1) or '없음',
        'n_ligand_copies': len(good['ligands']),
        'good_contacts': good_text, 'good_site': good_kind,
        'wrong_contacts': wrong_text, 'wrong_site': wrong_kind,
        'lig_by_name_same': round(same['by_name'], 2) if same and same['by_name'] is not None else '',
        'lig_nearest_same': round(same['nearest'], 2) if same and same['nearest'] is not None else '',
        'protein_rmsd_same': round(same['protein_rmsd'], 2) if same else '',
        'swap_mapping': best_swap['mapping'] if best_swap else '',
        'lig_by_name_swap': (round(best_swap['by_name'], 2)
                             if best_swap and best_swap['by_name'] is not None else ''),
        'lig_nearest_swap': (round(best_swap['nearest'], 2)
                             if best_swap and best_swap['nearest'] is not None else ''),
        'protein_rmsd_swap': round(best_swap['protein_rmsd'], 2) if best_swap else '',
    }
    same_distance = distance(same) if same else None
    swap_distance = distance(best_swap) if best_swap else None
    row['judged_by'] = ('이름' if same and same['by_name'] is not None else '최근접')
    if same_distance is None:
        row['verdict'] = '판정 불가'
    elif same_distance < SAME_POSE_RMSD:
        row['verdict'] = '같은 포즈'            # 구조는 같은데 라벨만 크게 다름
    elif swap_distance is not None and swap_distance < SAME_POSE_RMSD:
        row['verdict'] = '대칭 동등'            # (가) 사슬을 바꾸면 겹침
    else:
        row['verdict'] = '다른 배치'            # (나) 어떻게 겹쳐도 다름
    return row


# ────────────────────────────────────────────────────────────────────────────
# 본 실행
# ────────────────────────────────────────────────────────────────────────────

def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def run(args):
    global _WRITE_ROOT
    work_dir = Path(os.path.abspath(args.work_dir))
    _WRITE_ROOT = work_dir
    eval_dir = work_dir / 'out' / EVAL_STAGE
    report = json.loads((eval_dir / 'eval_report.json').read_text(encoding='utf-8'))
    split = report.get('split')
    if split == 'test' and not args.allow_test:
        raise RuntimeError('마지막 평가가 test 입니다. test 의 실패를 들여다보지 않습니다. '
                           '(정말 필요하면 --allow-test)')
    out_dir = work_dir / 'out' / OUT_NAME
    targets_path = out_dir / f'{args.scorer}_{split}_targets.csv'
    if not targets_path.is_file():
        raise FileNotFoundError(f'{targets_path} 가 없습니다. analyze_failures.py 를 먼저 돌리세요.')

    wanted = {}
    for row in read_rows(targets_path):
        if row['category'] != 'missed' or not row['first_good_rank']:
            continue
        rank = int(row['first_good_rank'])
        if args.min_rank <= rank <= args.near_rank:
            wanted[row['system_id']] = rank
    picked, good = {}, {}
    prediction_path = eval_dir / f'{split}_predictions_{args.scorer}.csv'
    if not prediction_path.is_file():
        legacy = eval_dir / f'test_predictions_{args.scorer}.csv'
        if legacy.is_file():
            prediction_path = legacy      # 2026-11-26 이전 산출물
    for row in read_rows(prediction_path):
        system_id = row['system_id']
        if system_id not in wanted:
            continue
        rank = int(row['pred_rank'])
        if rank == 1:
            picked[system_id] = row
        if rank == wanted[system_id]:
            good[system_id] = row
    cif_path, program = {}, {}
    needed = {r['pose_id'] for r in list(picked.values()) + list(good.values())}
    for row in read_rows(work_dir / 'out' / SPLIT_STAGE / f'{split}.csv'):
        if row['pose_id'] in needed:
            cif_path[row['pose_id']] = row.get('cif_path', '')
            program[row['pose_id']] = row.get('model', '')

    print('=' * 78, flush=True)
    print(f'포즈 짝 비교 — {args.scorer} · {split} 셋 · 좋은 포즈가 '
          f'{args.min_rank}~{args.near_rank}등이었던 놓친 타겟 {len(wanted)}개', flush=True)
    print('=' * 78, flush=True)
    print(f'  {"타겟":<34}{"프로그램":<10}{"sc_rmsd":<12}{"그대로":>8}{"바꿔서":>8}  '
          f'{"좋은 포즈 자리":<12}{"판정"}', flush=True)

    rows = []
    for system_id in sorted(wanted, key=lambda s: float(picked[s]['sc_rmsd']) if s in picked else 0):
        if system_id not in picked or system_id not in good:
            continue
        wrong_id, good_id = picked[system_id]['pose_id'], good[system_id]['pose_id']
        row = {'system_id': system_id, 'wrong_pose_id': wrong_id, 'good_pose_id': good_id,
               'wrong_program': program.get(wrong_id, ''), 'good_program': program.get(good_id, ''),
               'wrong_sc_rmsd': picked[system_id]['sc_rmsd'],
               'good_sc_rmsd': good[system_id]['sc_rmsd'],
               'good_rank': wanted[system_id]}
        try:
            wrong_pose = parse_pose(cif_path[wrong_id])
            good_pose = parse_pose(cif_path[good_id])
            if not wrong_pose['ligands'] or not good_pose['ligands']:
                raise ValueError('리간드를 찾지 못했습니다')
            row.update(compare_pair(wrong_pose, good_pose, args.contact_cutoff))
            row['ligand_rule'] = f'{wrong_pose["ligand_rule"]}/{good_pose["ligand_rule"]}'
        except Exception as exc:                      # 한 타겟이 실패해도 나머지는 봅니다
            row['verdict'] = '오류'
            row['error'] = f'{type(exc).__name__}: {exc}'
        rows.append(row)

        def shown(by_name, nearest):
            if by_name not in ('', None):
                return f'{float(by_name):.2f}'
            return f'~{float(nearest):.2f}' if nearest not in ('', None) else '-'
        programs = (row['wrong_program'] if row['wrong_program'] == row['good_program']
                    else f'{row["wrong_program"]}/{row["good_program"]}')
        print(f'  {system_id[:32]:<34}{programs:<10}'
              f'{float(row["wrong_sc_rmsd"]):.2f}/{float(row["good_sc_rmsd"]):.2f}  '
              f'{shown(row.get("lig_by_name_same"), row.get("lig_nearest_same")):>8}'
              f'{shown(row.get("lig_by_name_swap"), row.get("lig_nearest_swap")):>8}  '
              f'{row.get("good_site", ""):<12}{row["verdict"]}'
              + (f'  ({row["error"]})' if row.get('error') else ''), flush=True)

    verdicts = {}
    for row in rows:
        verdicts[row['verdict']] = verdicts.get(row['verdict'], 0) + 1
    by_site = {}
    for row in rows:
        key = f'{row["verdict"]} · {row.get("good_site") or "?"}'
        by_site[key] = by_site.get(key, 0) + 1
    print('-' * 78, flush=True)
    print('  판정 집계', flush=True)
    for name in ('대칭 동등', '같은 포즈', '다른 배치', '판정 불가', '오류'):
        if verdicts.get(name):
            print(f'    {name:<8}{verdicts[name]:>4}', flush=True)
    print('    대칭 동등 = 사슬을 바꿔 겹치면 같은 자리 -> 라벨·평가 기준 쪽 문제 (가)', flush=True)
    print('    같은 포즈 = 그대로 겹쳐도 같은 자리인데 sc_rmsd 만 다름 -> 라벨 쪽 문제', flush=True)
    print('    다른 배치 = 어떻게 겹쳐도 다름 -> 입력이 그 차이를 못 담는 문제 (나)', flush=True)
    print('    (~ 가 붙은 거리는 원자 이름이 달라 최근접 기준으로 잰 값입니다)', flush=True)

    stem = f'{args.scorer}_{split}_pose_pairs'
    fields = ['system_id', 'verdict', 'judged_by', 'wrong_program', 'good_program',
              'wrong_sc_rmsd', 'good_sc_rmsd', 'good_rank', 'n_protein_chains',
              'equivalent_chains', 'n_ligand_copies', 'lig_by_name_same', 'lig_nearest_same',
              'protein_rmsd_same', 'swap_mapping', 'lig_by_name_swap', 'lig_nearest_swap',
              'protein_rmsd_swap', 'good_site', 'good_contacts', 'wrong_site',
              'wrong_contacts', 'ligand_rule', 'wrong_pose_id', 'good_pose_id', 'error']
    _guard_write(out_dir).mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f'{stem}.csv', rows, fields)
    write_json(out_dir / f'{stem}.json', {
        'version': VERSION, 'run_utc': datetime.now(timezone.utc).isoformat(),
        'scorer': args.scorer, 'split': split, 'targets': len(rows),
        'rank_range': [args.min_rank, args.near_rank], 'contact_cutoff': args.contact_cutoff,
        'same_pose_rmsd': SAME_POSE_RMSD, 'verdicts': verdicts, 'verdict_by_site': by_site,
        'note': '예측 포즈 두 개를 서로 비교했습니다. 정답 구조는 읽지 않았습니다.'})
    print('=' * 78, flush=True)
    print(f'산출물: {out_dir}/{stem}.csv · .json', flush=True)
    print('=' * 78, flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument('--scorer', default='gat_recipe')
    parser.add_argument('--near-rank', type=int, default=5,
                        help='좋은 포즈의 최고 순위가 이 값 이하인 놓친 타겟을 봅니다 (기본 5).')
    parser.add_argument('--min-rank', type=int, default=2,
                        help='좋은 포즈의 최고 순위 하한 (기본 2). --min-rank 26 --near-rank 100 '
                             '처럼 주면 "못 알아봄" 그룹을 볼 수 있습니다.')
    parser.add_argument('--contact-cutoff', type=float, default=4.5,
                        help='리간드와 단백질 원자의 접촉 거리(Å).')
    parser.add_argument('--allow-test', action='store_true')
    return run(parser.parse_args())


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
