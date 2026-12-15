#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 4 — test 셋 블라인드 재순위와 베이스라인 비교.

학습된 모델로 test 타겟의 포즈 100개를 **정답을 보지 않고** 점수 내려 정렬하고,
기준선들과 나란히 놓습니다.

**이 단계가 하는 일 중 가장 중요한 것은 "유의한가"를 판정하는 것입니다.**
val 에서 `gat_hybrid` 0.7237 vs `gat_pure` 0.7096 같은 차이는 타겟 6개 분량이고,
같은 모델을 두 번 돌려도 타겟 2개가 흔들립니다. 그래서 수치만 늘어놓지 않고
**시스템 단위 짝 비교의 표준오차와 2σ 문턱**을 함께 냅니다(이미 고정된 평가 눈금).

기준선 (전부 GT 없이 계산 가능한 것들):
  random              무작위 정렬. 고정 시드로 실제 섞고, 기대값도 함께 적습니다
  conf_rank           생성 모델이 낸 ranking_score
  conf_iptm           ipTM
  cons_nn2_total      2Å 이내 이웃 포즈 수 (순수 Consensus)
  cons_nn1_total      1Å 이내 이웃 포즈 수
  cons_nearest_dist   가장 가까운 다른 포즈까지의 거리 (작을수록 좋음 → 부호 반전)
  <실험 이름>          학습된 모델들

[GT 금지 규칙] 점수를 낼 때 `sc_rmsd` 는 어디에도 들어가지 않습니다. 채점할 때만 씁니다.

산출물: out/evaluate_ranking/
    <split>_predictions_<실험>.csv   타겟별 포즈 점수·순위·실제 sc_rmsd
                                     (--split 에 따라 val_predictions_* / test_predictions_*)
    benchmark_comparison.csv      모든 채점자의 지표를 한 표로
    paired_tests.csv              짝 비교와 2σ 판정
    eval_report.json              전체 기록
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
import hashlib
import importlib.util
import json
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'evaluate_ranking_1.0.0'
OUT_NAME = 'evaluate_ranking'
SPLIT_STAGE = 'prepare_splits'
FEATURE_STAGE = 'extract_features'
TRAIN_STAGE = 'train_gnn'
DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))

# (이름, global feature 열, 부호). 부호 -1 = 값이 작을수록 좋은 포즈.
DEFAULT_BASELINES = (
    ('conf_rank', 'conf_rank', +1),
    ('conf_iptm', 'conf_iptm', +1),
    ('cons_nn2_total', 'cons_nn2_total', +1),
    ('cons_nn1_total', 'cons_nn1_total', +1),
    ('cons_nearest_dist', 'cons_nearest_dist', -1),
)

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


def safe_mkdir(path):
    target = _guard_write(path)
    target.mkdir(parents=True, exist_ok=True)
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


def load_config_module():
    found = next((d / 'pipeline' / '01_split' / 'prepare_splits.py'
                  for d in Path(__file__).resolve().parents
                  if (d / 'pipeline' / '01_split' / 'prepare_splits.py').is_file()), None)
    if found is None:
        raise RuntimeError('pipeline/01_split/prepare_splits.py 를 찾지 못했습니다.')
    spec = importlib.util.spec_from_file_location('gnn_prepare_splits', found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ────────────────────────────────────────────────────────────────────────────
# 짝 비교
# ────────────────────────────────────────────────────────────────────────────

def generator_mix(scores, groups, pose_model, labels):
    """채점자가 **1위로 고른 포즈들이 어느 생산기에서 왔는지** 세어 줍니다.

    왜 이걸 봐야 하는가. val 에서 생산기 기준선을 재 보니 생산기마다 품질이 크게
    다릅니다 — 기대 Top-1 이 `pt2` 0.700, `af3` 0.674, `bt2` 0.673, `of3` 0.631
    입니다(무작위 0.670). **"항상 pt2 를 믿는다"만으로 0.700 이 나옵니다.**

    그러면 우리 모델의 0.726 중 얼마가 "포즈를 가려낸 것"이고 얼마가 "생산기를
    고른 것"인지 알아야 합니다. 1위 선택의 생산기 구성이 균등(각 25%)에 가까우면
    모델은 생산기 정체성을 쓰지 않고 포즈 자체를 봅니다. `pt2` 가 60~70% 를
    넘으면 상당 부분이 생산기 고르기입니다.

    생산기를 아는 것 자체는 반칙이 아닙니다 — 배포 시점에도 어느 프로그램이 만든
    포즈인지 압니다. 다만 **그게 성능의 대부분이면 GNN 을 만들 이유가 없습니다.**
    그래서 재는 것입니다.

    같이 내는 `hit_rate_by_generator` 는 "그 생산기를 1위로 골랐을 때 실제로
    맞은 비율"입니다. 어느 생산기를 고를 때 잘 틀리는지가 보입니다.
    """
    import numpy as np
    picks, hits = {}, {}
    for pose_ids in groups.values():
        usable = [p for p in pose_ids if p in scores and np.isfinite(labels[p])]
        if not usable:
            continue
        value = np.array([scores[p] for p in usable], dtype=float)
        top = int(np.argmax(value))                 # 표의 Top-1 과 같은 규칙
        gen = pose_model.get(usable[top], '미확인')
        picks[gen] = picks.get(gen, 0) + 1
        hits.setdefault(gen, []).append(float(labels[usable[top]] < 2.0))
    total = sum(picks.values()) or 1
    return {'picks': {g: picks[g] for g in sorted(picks)},
            'share': {g: round(picks[g] / total, 4) for g in sorted(picks)},
            'hit_rate': {g: round(float(np.mean(hits[g])), 4) for g in sorted(hits)}}


def paired_difference(rows_a, rows_b, key):
    """같은 타겟끼리 짝지어 차이와 표준오차를 냅니다.

    타겟마다 두 채점자의 성공 여부를 뺀 값 d_i 를 만들고, 그 평균과 표준오차를
    봅니다. **짝을 지어야** "이 타겟은 원래 어렵다" 같은 공통 요인이 상쇄됩니다.
    짝을 안 지으면 타겟 난이도의 분산이 그대로 남아 차이를 못 봅니다.
    """
    import numpy as np
    by_a = {r['system_id']: r for r in rows_a}
    by_b = {r['system_id']: r for r in rows_b}
    shared = sorted(set(by_a) & set(by_b))
    if not shared:
        return None
    diff = np.array([by_a[s][key] - by_b[s][key] for s in shared], dtype=float)
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float('nan')
    sigma = float(mean / se) if se and se == se and se > 0 else float('nan')
    return {'n_systems': len(shared), 'mean_diff': mean, 'paired_se': se,
            'sigma': sigma, 'significant_2sigma': bool(abs(sigma) >= 2.0),
            'wins': int((diff > 0).sum()), 'losses': int((diff < 0).sum()),
            'ties': int((diff == 0).sum())}


# ────────────────────────────────────────────────────────────────────────────
# 채점자
# ────────────────────────────────────────────────────────────────────────────

def score_with_baseline(records, column, direction, global_names):
    """global feature 한 열을 그대로 점수로 씁니다. 없으면 None."""
    import numpy as np
    if column not in global_names:
        return None
    index = global_names.index(column)
    scores = {}
    for pose_id, record in records.items():
        value = float(record['global'][index])
        scores[pose_id] = direction * value if np.isfinite(value) else -np.inf
    return scores


def _average_ranks(value):
    """동점에 **평균 순위**를 주는 순위 계산 (0 = 최하위).

    이게 이번 앙상블 실패의 원인이었습니다. 처음에는 `argsort(argsort(v))` 로
    순위를 냈는데, 그 방식은 **동점에 임의의 서로 다른 순위**를 줍니다. 배열에
    먼저 있던 포즈가 그냥 더 높은 순위를 받습니다.

    `cons_nn2_total` 은 "2Å 안 이웃 포즈의 개수" — **정수**입니다. 그래서 맨 위에
    동점이 수없이 깔립니다. 그 동점들에 가짜 순서를 매겨 평균에 넣으면, 모델이
    1등으로 올려야 할 포즈가 가짜 순서 때문에 끌려 내려갑니다. 실제로 val 에서
    `ens_gat_cons` 가 0.7049 로 **두 구성원(각 0.7237)보다 낮게** 나왔고, 반면
    점수가 연속값인 모델끼리의 `ens_three_models` 는 0.7190 으로 거의 안 떨어졌습니다.
    **동점이 많은 열이 들어간 앙상블만 망가졌다** — 원인이 여기라는 증거입니다.

    평균 순위를 쓰면 동점은 한 덩어리로 같은 값을 받고, **그 안의 순서는 다른
    채점자가 정합니다.** 합의도가 후보를 좁히고 모델이 그 안에서 고르는 것 —
    애초에 기대했던 조합이 이제야 가능해집니다.
    """
    import numpy as np
    value = np.asarray(value, dtype=float)
    order = np.argsort(value, kind='stable')
    ranks = np.empty(len(value), dtype=float)
    sorted_value = value[order]
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and sorted_value[stop + 1] == sorted_value[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop)
        start = stop + 1
    return ranks


def score_with_ensemble(members, groups, weights=None):
    """채점자 여러 개를 **타겟 안 평균 순위**로 섞어 하나의 점수로 만듭니다.

    왜 이걸 넣는가. val 짝 비교에서 `gat_hybrid` 와 `cons_nn2_total` 은 Top-1 이
    동점이었는데, 내부를 보면 **승 19 패 19 무 389** 였습니다. 두 채점자가 같은
    타겟에서 틀리는 게 아니라 **서로 다른 38개 타겟에서 엇갈립니다.** 성적이 같다는
    것과 보는 것이 같다는 것은 다릅니다. 오차가 어긋나 있으면 섞어서 둘보다
    나아질 수 있고, 이건 GPU 없이 확인됩니다.

    왜 점수를 그대로 평균하지 않는가: 단위가 다릅니다(iptm 은 0~1, 이웃까지의 거리는
    Å, 모델 점수는 범위 없음). 분산이 큰 쪽이 결과를 독점합니다. **타겟 안에서
    순위로 바꾸면** 단위가 사라지고 각 채점자가 정해진 몫만 갖습니다.

    `weights` 를 주면 몫을 다르게 할 수 있습니다. 예를 들어 `[0.9, 0.1]` 은
    "앞의 채점자가 사실상 결정하고, 뒤의 채점자는 **동점만 깬다**" 가 됩니다.
    동점이 많은 열(정수 카운트)과 연속값 모델을 짝지을 때 이게 자연스러운 모양입니다.

    순위는 타겟마다 [0, 1] 로 정규화합니다. 타겟별 포즈 수가 달라도 표의 무게가
    같아지도록 하기 위한 것입니다.
    """
    import numpy as np
    if weights is None:
        weights = [1.0] * len(members)
    if len(weights) != len(members):
        raise ValueError(f'weights 개수({len(weights)})가 members({len(members)})와 다릅니다.')
    total_weight = float(sum(weights)) or 1.0
    out = {}
    for pose_ids in groups.values():
        usable = [p for p in pose_ids if all(p in m for m in members)]
        if len(usable) < 2:
            continue
        blended = np.zeros(len(usable), dtype=float)
        span = float(len(usable) - 1)
        for member, weight in zip(members, weights):
            value = np.array([member[p] for p in usable], dtype=float)
            value = np.where(np.isfinite(value), value, -np.inf)
            blended += float(weight) * (_average_ranks(value) / span)
        for pose_id, score in zip(usable, blended / total_weight):
            out[pose_id] = float(score)
    return out


def infer_directions(columns, split_csv, cache_module, feature_dir, losses_module,
                     max_systems=200, seed=0):
    """각 global feature 열의 부호를 **train 에서** 정합니다.

    왜 train 인가: 어떤 열은 클수록 좋고(이웃 포즈 수) 어떤 열은 작을수록 좋습니다
    (가장 가까운 포즈까지의 거리). 그 1비트를 평가할 셋에서 정하면 그 셋의 라벨을
    보고 기준선을 만드는 셈이라 비교가 불공정해집니다. train 에서 정하고 그대로
    val/test 에 적용합니다.

    돌려주는 값: {열 이름: (부호, train 에서의 평균 타겟내 rho)}
    """
    import numpy as np
    labels, groups = {}, {}
    with Path(split_csv).open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            value = row.get('sc_rmsd', '')
            if value in ('', 'nan', 'None'):
                continue
            labels[row['pose_id']] = float(value)
            groups.setdefault(row['system_id'], []).append(row['pose_id'])

    rng = np.random.default_rng(seed)
    chosen = sorted(groups)
    if len(chosen) > max_systems:
        chosen = [chosen[i] for i in rng.choice(len(chosen), max_systems, replace=False)]

    reader = cache_module.CacheReader(feature_dir)
    sums = {name: [] for name in columns}
    try:
        for system_id in chosen:
            pose_ids = [p for p in groups[system_id] if p in labels]
            try:
                values = np.array([reader.get(p)['global'] for p in pose_ids], dtype=float)
            except KeyError:
                continue
            rmsd = np.array([labels[p] for p in pose_ids], dtype=float)
            if len(rmsd) < 3:
                continue
            for index, name in enumerate(columns):
                column = values[:, index]
                if not np.isfinite(column).all() or column.std() == 0:
                    continue
                # 점수는 "클수록 좋다"로 쓰므로 -rmsd 와의 상관을 봅니다.
                sums[name].append(losses_module.spearman(column, -rmsd))
    finally:
        reader.close()

    out = {}
    for name in columns:
        values = [v for v in sums[name] if v == v]
        mean = float(np.mean(values)) if values else 0.0
        out[name] = (1 if mean >= 0 else -1, round(mean, 4))
    return out


def score_random(records, seed):
    """고정 시드 무작위. 실제로 섞어서 한 번의 결과를 냅니다."""
    import numpy as np
    rng = np.random.default_rng(seed)
    keys = sorted(records)
    values = rng.random(len(keys))
    return {k: float(v) for k, v in zip(keys, values)}


def score_with_model(checkpoint_path, dataset, dataset_module, models_module, device,
                     amp_dtype, batch_targets, verbose_every=50):
    """학습된 모델로 모든 포즈에 점수를 냅니다."""
    import torch
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = models_module.build_model(state['model_config'], state['node_dim'],
                                      state['edge_dim'], state['global_dim']).to(device)
    try:
        model.load_state_dict(state['model'])
    except RuntimeError as exc:
        # 모델 코드를 바꾼 뒤 옛 체크포인트를 읽으면 여기서 걸립니다. 조용히 일부만
        # 읽히면 평가가 통째로 거짓이 되므로, 무엇이 어긋났는지 밝히고 멈춥니다.
        raise RuntimeError(
            f'체크포인트가 지금 모델 구조와 맞지 않습니다: {checkpoint_path}\n'
            f'  src/models.py 를 바꾼 뒤에는 그 실험을 **다시 학습**해야 합니다.\n'
            f'  원본 오류: {exc}') from None
    model.eval()
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_targets, shuffle=False, num_workers=0,
        collate_fn=dataset_module.collate_groups)
    scores = {}
    with torch.no_grad():
        for index, batch in enumerate(loader, start=1):
            batch = dataset_module.move_to(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                out = model(batch)
            out = out.float().cpu().numpy()
            for pose_id, value in zip(batch['pose_ids'], out):
                scores[pose_id] = float(value)
            if verbose_every and index % verbose_every == 0:
                print(f'    배치 {index}/{len(loader)} · {len(scores):,} 포즈', flush=True)
    return scores, {'epoch': state.get('epoch'), 'monitor': state.get('monitor'),
                    'value': state.get('value'),
                    'parameters': models_module.count_parameters(model)}


# ────────────────────────────────────────────────────────────────────────────
# 채점
# ────────────────────────────────────────────────────────────────────────────

def grade(scores, groups, labels, losses_module, topk, thresholds):
    """채점자 하나의 타겟별 지표와 집계를 냅니다."""
    import numpy as np
    rows = []
    for system_id, pose_ids in groups.items():
        usable = [p for p in pose_ids if p in scores and np.isfinite(labels[p])]
        if not usable:
            continue
        s = np.array([scores[p] for p in usable], dtype=float)
        r = np.array([labels[p] for p in usable], dtype=float)
        row = losses_module.system_metrics(s, r, topk=topk, thresholds=thresholds)
        row['system_id'] = system_id
        rows.append(row)
    return losses_module.aggregate_metrics(rows, topk=topk, thresholds=thresholds), rows


# ────────────────────────────────────────────────────────────────────────────
# 본 실행
# ────────────────────────────────────────────────────────────────────────────

def run(args):
    global _WRITE_ROOT
    started = time.perf_counter()
    work_dir = Path(os.path.abspath(args.work_dir))
    _WRITE_ROOT = work_dir

    splits_module = load_config_module()
    config_path = args.config or (work_dir / 'configs' / 'default_config.yaml')
    if not Path(config_path).is_file():
        raise FileNotFoundError(f'설정 파일이 없습니다: {config_path}')
    config = splits_module.load_config(config_path)
    cfg = splits_module.config_get

    out_dir = safe_mkdir(work_dir / 'out' / (args.out_name or OUT_NAME))
    safe_mkdir(work_dir / 'cache')
    os.environ['XDG_CACHE_HOME'] = str(work_dir / 'cache')
    short_tmp = os.environ.get('SLURM_TMPDIR') or '/tmp'
    if len(short_tmp) < 40:
        for key in ('TMPDIR', 'TMP', 'TEMP'):
            os.environ[key] = short_tmp

    import numpy as np
    import torch

    dataset_module = load_src_module('dataset')
    models_module = load_src_module('models')
    losses_module = load_src_module('losses')
    cache_module = load_src_module('pose_cache')

    print('=' * 78, flush=True)
    print(f'STEP 4 — {args.split} 셋 블라인드 재순위', flush=True)
    print('=' * 78, flush=True)

    split_dir = args.split_dir or (work_dir / 'out' / SPLIT_STAGE)
    feature_dir = work_dir / 'out' / FEATURE_STAGE
    train_dir = work_dir / 'out' / TRAIN_STAGE
    graph_spec = json.loads((feature_dir / 'graph_spec.json').read_text(encoding='utf-8'))
    scaler = pickle.loads((feature_dir / 'feature_scaler.pkl').read_bytes())
    global_names = list(graph_spec.get('global_feature_columns', []))

    eval_cfg = config.get('eval', {}) or {}
    topk = tuple(int(k) for k in eval_cfg.get('topk', (1, 3, 5)))
    thresholds = tuple(float(t) for t in eval_cfg.get('success_thresholds', (2.0, 1.0)))
    graph_config = {
        'inter_edge_cutoff': float(cfg(config, 'graph', 'inter_edge_cutoff', default=5.0)),
        'intra_edge_cutoff': float(cfg(config, 'graph', 'intra_edge_cutoff', default=2.0)),
        'num_rbf': int(cfg(config, 'graph', 'num_rbf', default=16)),
        'rbf_min': float(cfg(config, 'graph', 'rbf_min', default=0.0)),
        'rbf_max': float(cfg(config, 'graph', 'rbf_max', default=6.0)),
    }

    # ── 포즈 목록과 라벨 ────────────────────────────────────────────────────
    split_csv = split_dir / f'{args.split}.csv'
    if not split_csv.is_file():
        raise FileNotFoundError(f'Step 1 산출물이 없습니다: {split_csv}')
    labels, groups, pose_model = {}, {}, {}
    with split_csv.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            value = row.get('sc_rmsd', '')
            if value in ('', 'nan', 'None'):
                continue
            labels[row['pose_id']] = float(value)
            groups.setdefault(row['system_id'], []).append(row['pose_id'])
            if row.get('model'):
                pose_model[row['pose_id']] = row['model']

    # ── 제외 목록 ──────────────────────────────────────────────────────────
    # **왜 이 옵션이 있는가.** 라벨(`sc_rmsd`) 이 일부 시스템에서 구조를 반영하지
    # 못한다는 것이 확인됐습니다(자세한 것은 LABEL_ISSUE.md). 좌표상 거의 같은 두
    # 포즈에 3Å 넘게 다른 값이 붙고, 사슬 2개 이상인 타겟에 몰려 있습니다. 더 나쁜
    # 것은 그 분포가 고르지 않다는 점입니다 — val 에서 모델이 맞힌 타겟의 12.9%,
    # **틀렸다고 집계된 타겟의 37.3%** 가 영향권입니다. 실패 쪽에 3배 농축돼 있으니,
    # 그 타겟들을 포함한 채 "모델이 기준선을 넘는가"를 판정하면 모델에게 불리한
    # 방향으로 기울어집니다.
    #
    # 라벨이 정리될 때까지 **영향받지 않은 타겟만으로** 모델과 기준선을 같은 조건에서
    # 재기 위한 옵션입니다. 기본값은 제외 없음이라 옵션을 주지 않으면 동작이 같습니다.
    # 제외한 타겟 수는 eval_report.json 에 남겨, 어떤 모집단에서 잰 수치인지 나중에
    # 헷갈리지 않게 합니다.
    excluded, excluded_in_split = set(), []
    if args.exclude_systems:
        exclude_path = Path(args.exclude_systems)
        if not exclude_path.is_file():
            raise FileNotFoundError(f'제외 목록이 없습니다: {exclude_path}')
        text = exclude_path.read_text(encoding='utf-8').splitlines()
        if exclude_path.suffix.lower() == '.csv':
            # CSV 면 첫 열을 system_id 로 봅니다(label_issue_systems.csv 형식).
            rows = list(csv.reader(text))
            header = rows[0] if rows else []
            start = 1 if header and header[0].strip() == 'system_id' else 0
            names = [r[0].strip() for r in rows[start:] if r and r[0].strip()]
        else:
            names = [line.strip() for line in text if line.strip()]
        excluded = set(names)
        excluded_in_split = sorted(s for s in groups if s in excluded)
        for system_id in excluded_in_split:
            for pose_id in groups.pop(system_id):
                labels.pop(pose_id, None)
                pose_model.pop(pose_id, None)
        missing = len(excluded) - len(excluded_in_split)
        print(f'  제외  : {exclude_path.name} 의 {len(excluded):,}개 중 이 split 에 '
              f'있던 {len(excluded_in_split):,}개를 뺐습니다'
              + (f' (나머지 {missing:,}개는 다른 split)' if missing > 0 else ''), flush=True)

    reader = cache_module.CacheReader(feature_dir)
    try:
        cached = set(reader.keys())
        # global feature 만 가볍게 모읍니다(전체 레코드를 들고 있으면 수 GB 입니다).
        records = {}
        for pose_id in list(labels):
            if pose_id not in cached:
                del labels[pose_id]
                continue
            records[pose_id] = {'global': reader.get(pose_id)['global']}
    finally:
        reader.close()
    groups = {s: [p for p in v if p in labels] for s, v in groups.items()}
    groups = {s: v for s, v in groups.items() if v}
    print(f'  {args.split:<5} : 타겟 {len(groups):,} · 포즈 {len(labels):,}', flush=True)
    if not groups:
        raise RuntimeError('평가할 포즈가 없습니다. Step 2 캐시를 확인하세요.')

    device = torch.device(args.device if args.device
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    amp_dtype = None
    if device.type == 'cuda' and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f'  장치  : {device} · AMP {amp_dtype if amp_dtype else "끔"}', flush=True)

    # ── 채점자 모으기 ───────────────────────────────────────────────────────
    scorers, scorer_info = {}, {}
    print('-' * 78, flush=True)
    print('[1/3] 기준선 점수', flush=True)
    scorers['random'] = score_random(records, args.seed)
    scorer_info['random'] = {'kind': 'baseline', 'note': f'고정 시드 {args.seed}'}
    print(f'  random                : {len(scorers["random"]):,} 포즈', flush=True)

    if args.baselines == 'all':
        # global feature 18개 **전부**를 기준선으로 돌립니다. 한 열이 우리 모델을
        # 이기고 있는데 그걸 모르는 상황을 막기 위해서입니다(실제로 모델과 상관이
        # 가장 높은 conf_lig_iptm 이 처음 목록에 빠져 있었습니다).
        print('  기준선 부호를 train 에서 정합니다...', flush=True)
        directions = infer_directions(global_names, split_dir / 'train.csv',
                                      cache_module, feature_dir, losses_module,
                                      args.direction_systems, args.seed)
        plan = [(name, name, directions[name][0]) for name in global_names]
    else:
        directions = {}
        plan = list(DEFAULT_BASELINES)

    for name, column, direction in plan:
        found = score_with_baseline(records, column, direction, global_names)
        if found is None:
            print(f'  {name:<22}: 건너뜀 (캐시에 {column} 열이 없습니다)', flush=True)
            continue
        scorers[name] = found
        info = {'kind': 'baseline', 'column': column, 'direction': direction}
        if name in directions:
            info['train_rho'] = directions[name][1]
        scorer_info[name] = info
        extra = (f' · train rho {directions[name][1]:+.3f}') if name in directions else ''
        print(f'  {name:<22}: {len(found):,} 포즈 (부호 {direction:+d}){extra}', flush=True)

    print('-' * 78, flush=True)
    print('[2/3] 학습된 모델 점수', flush=True)
    # **채점은 기본적으로 fp32 입니다.** 학습은 bf16 AMP 로 하지만 채점까지 bf16 으로
    # 하면 안 됩니다. bf16 은 가수가 8비트라 1.0 근처의 분해능이 약 0.008 인데,
    # 이 모델의 **타겟 안 점수 폭이 그보다 겨우 몇 배**입니다(listwise 손실이
    # log16 에 붙어 있던 것이 그 증거입니다). 그래서 포즈 수십 개가 같은 bf16 값으로
    # 뭉개지고, 그 동점이 CSV 행 순서로 깨집니다 — 측정에서 `gat_hybrid` 의 1위 동점이
    # **평균 5.4개**로 나온 이유입니다. 모델도 모르는 사이에 "먼저 나온 생산기"라는
    # 공짜 사전지식을 받고 있었고, 동시에 제 분해능을 잃고 있었습니다.
    # 평가는 3분이면 끝나므로 정확도를 택합니다. 학습의 bf16 은 그대로입니다.
    score_amp = amp_dtype if args.amp_scoring else None
    print(f'  채점 정밀도: {"bf16/fp16 (AMP)" if score_amp else "fp32"}', flush=True)
    experiments = args.experiments or eval_cfg.get('experiments', [])
    dataset = None
    for exp in experiments:
        checkpoint = train_dir / exp / 'best_model.pt'
        if not checkpoint.is_file():
            print(f'  {exp:<18}: 건너뜀 (best_model.pt 없음)', flush=True)
            continue
        if dataset is None:
            dataset = dataset_module.PoseGroupDataset(
                split_csv, feature_dir, graph_config, cache_module,
                poses_per_target=None, scaler=scaler, seed=args.seed,
                max_edges=args.max_edges)
        print(f'  {exp:<18}: 채점 중...', flush=True)
        found, info = score_with_model(checkpoint, dataset, dataset_module, models_module,
                                       device, score_amp, args.batch_targets,
                                       args.verbose_every)
        scorers[exp] = found
        scorer_info[exp] = {'kind': 'model', 'checkpoint': str(checkpoint), **info}
        print(f'  {exp:<18}: {len(found):,} 포즈 · 학습 epoch {info.get("epoch")}', flush=True)

    # ── 생산기 기준선 — **"포즈를 고르지 않고 생산기만 고르면" 얼마인가** ──
    # 이걸 재야 하는 이유. 지금까지 모든 채점자가 0.712~0.724 한 칸에 모여 있습니다.
    # 모델 6종, 기준선 18종, 앙상블 7종 전부. 그런데 우리가 정말로 "포즈를 고르는
    # 능력"을 재고 있는지 확인한 적이 없습니다. af3 의 포즈가 pt2 의 포즈보다 그냥
    # 더 좋다면, 표의 숫자 대부분은 **포즈 선별이 아니라 생산기 품질**입니다.
    #
    # 한 생산기의 포즈 전부에 같은 점수를 줍니다. 그러면
    #   top1_expected = 그 생산기 포즈 중 합격 비율  = "그 생산기를 믿는다"의 값
    # 이 됩니다. 이 줄이 우리 모델과 비슷하면, 모델은 생산기 고르기만 한 셈입니다.
    if pose_model and not args.no_generator_baselines:
        names = sorted({pose_model[p] for p in labels if p in pose_model})
        for gen in names:
            found = {p: (1.0 if pose_model.get(p) == gen else 0.0) for p in labels}
            key = f'gen_{gen}'
            scorers[key] = found
            scorer_info[key] = {'kind': 'generator', 'generator': gen}
            share = sum(1 for p in labels if pose_model.get(p) == gen) / max(len(labels), 1)
            print(f'  {key:<22}: {len(found):,} 포즈 · 이 생산기 몫 {share:.1%}', flush=True)

    # ── 앙상블(ensemble) — 학습 없이 기존 채점자들을 섞습니다 ──────────────
    for spec in (eval_cfg.get('ensembles') or []):
        name = spec.get('name')
        members = list(spec.get('members') or [])
        missing = [m for m in members if m not in scorers]
        if not name or len(members) < 2 or missing:
            print(f'  {str(name):<22}: 건너뜀 (없는 구성원 {missing or members})', flush=True)
            continue
        weights = spec.get('weights')
        scorers[name] = score_with_ensemble([scorers[m] for m in members], groups, weights)
        scorer_info[name] = {'kind': 'ensemble', 'members': members, 'weights': weights}
        shown = members if not weights else [f'{m}x{w:g}' for m, w in zip(members, weights)]
        print(f'  {name:<22}: {len(scorers[name]):,} 포즈 · 평균 순위 {shown}', flush=True)

    # ── 채점 ────────────────────────────────────────────────────────────────
    print('-' * 78, flush=True)
    print('[3/3] 채점과 짝 비교', flush=True)
    ambiguous = set()
    ambiguous_path = split_dir / 'label_ambiguous_systems.txt'
    if ambiguous_path.is_file():
        ambiguous = {l.strip() for l in
                     ambiguous_path.read_text(encoding='utf-8').splitlines() if l.strip()}
    clean_groups = {s: v for s, v in groups.items() if s not in ambiguous}

    summaries, per_system = {}, {}
    clean_summaries = {}
    for name, scores in scorers.items():
        summaries[name], per_system[name] = grade(scores, groups, labels, losses_module,
                                                  topk, thresholds)
        if ambiguous:
            clean_summaries[name], _ = grade(scores, clean_groups, labels, losses_module,
                                             topk, thresholds)

    # 표: 이득은 random 기준, 폭은 oracle - random
    tag = f'{thresholds[0]:g}'.replace('.', 'p')
    base_key = f'top{topk[0]}_success_{tag}'
    # 무작위 기준은 **해석적 기대값**(`random_{tag}`)을 씁니다. 타겟마다
    # near-native 포즈의 비율을 평균한 값이라 잡음이 없습니다. `random` 채점자의
    # Top-1 은 추첨을 한 번 한 결과라 표본 하나일 뿐입니다(표에는 같이 남깁니다).
    any_summary = next(iter(summaries.values())) if summaries else {}
    random_value = any_summary.get(f'random_{tag}')
    oracle_value = any_summary.get(f'oracle_{tag}')
    headroom = (oracle_value - random_value) if (random_value is not None
                                                 and oracle_value is not None) else None

    rows = []
    # **정렬 기준을 기대 Top-1 로 바꿨습니다.** 동점을 배열 순서로 깨는 지금까지의
    # Top-1 은 정수 카운트 채점자에게 공짜 사전지식을 줍니다. 모델은 동점이 없어
    # 두 값이 같으므로 모델의 자리는 변하지 않고, **기울어져 있던 기준선만
    # 제 위치로 내려옵니다.** 두 열을 나란히 두었으니 차이를 직접 보세요.
    expected_key = f'top1_expected_{tag}'
    order = sorted(summaries,
                   key=lambda n: -(summaries[n].get(expected_key)
                                   if summaries[n].get(expected_key) is not None
                                   else summaries[n].get(base_key) or 0))
    for name in order:
        s = summaries[name]
        # **이득도 기대 Top-1 에서 뺍니다.** 표의 정렬과 짝 검정이 이미 기대 Top-1
        # 기준인데 이득만 옛 Top-1 에서 재면, 동점이 많은 기준선에서 어긋납니다.
        # 깨끗한 test 331개의 `cons_nn1_total` 이 그 경우였습니다 — 옛 기준으로는
        # +0.0719(폭의 33.1%), 기대 Top-1 기준으로는 +0.0768(35.4%) 입니다.
        # 동점이 없는 모델은 두 값이 같으므로 달라지지 않습니다.
        scored = s.get(expected_key)
        if scored is None:
            scored = s.get(base_key)
        gain = (scored - random_value) if (random_value is not None
                                           and scored is not None) else None
        row = {'scorer': name, 'kind': scorer_info[name]['kind'],
               'n_systems': s.get('n_systems'),
               'gain_vs_random': round(gain, 4) if gain is not None else '',
               'share_of_headroom': (round(100 * gain / headroom, 1)
                                     if gain is not None and headroom else '')}
        for t in thresholds:
            tg = f'{t:g}'.replace('.', 'p')
            for k in topk:
                row[f'top{k}_{tg}'] = round(s.get(f'top{k}_success_{tg}', float('nan')), 4)
            row[f'oracle_{tg}'] = round(s.get(f'oracle_{tg}', float('nan')), 4)
            row[f'random_{tg}'] = round(s.get(f'random_{tg}', float('nan')), 4)
        row['top1_mean_rmsd'] = round(s.get('top1_mean_rmsd', float('nan')), 4)
        row['top1_median_rmsd'] = round(s.get('top1_median_rmsd', float('nan')), 4)
        row[f'top1_expected_{tag}'] = round(s.get(f'top1_expected_{tag}', float('nan')), 4)
        row['top_tie_size'] = round(s.get('top_tie_size', float('nan')), 2)
        row['top_tie_median'] = s.get('top_tie_median')
        row['top_tie_share_gt1'] = (round(s['top_tie_share_gt1'], 4)
                                    if s.get('top_tie_share_gt1') is not None else '')
        row['spearman'] = round(s.get('spearman', float('nan')), 4)
        # rho 가 **몇 개 타겟에서** 나온 값인지. 타겟 안에서 상수인 열(정수 카운트
        # 등)은 그 타겟의 rho 가 정의되지 않아 조용히 빠집니다. 그러면 남은 소수의
        # 타겟만으로 계산된 rho 가 전체에서 계산된 rho 와 같은 표에 나란히 서게
        # 됩니다 — 실제로 `cons_n_atoms` 가 rho 0.370 으로 우리 모델(0.348)보다
        # 높아 보였는데, train rho 는 +0.000 이었습니다. 비교 자체가 성립하지
        # 않았던 것입니다. 이 열이 있으면 그런 착각을 할 수 없습니다.
        row['spearman_n'] = s.get('spearman_n')
        if ambiguous:
            cs = clean_summaries.get(name, {})
            row['top1_excl_ambiguous'] = round(cs.get(base_key, float('nan')), 4)
        rows.append(row)

    fields = ['scorer', 'kind', 'n_systems', 'gain_vs_random', 'share_of_headroom']
    for t in thresholds:
        tg = f'{t:g}'.replace('.', 'p')
        fields += [f'top{k}_{tg}' for k in topk] + [f'oracle_{tg}', f'random_{tg}']
    fields += [f'top1_expected_{tag}', 'top_tie_size', 'top_tie_median',
               'top_tie_share_gt1',
               'top1_mean_rmsd', 'top1_median_rmsd', 'spearman', 'spearman_n']
    if ambiguous:
        fields.append('top1_excl_ambiguous')
    write_csv(out_dir / 'benchmark_comparison.csv', rows, fields)

    # 짝 비교: 모든 채점자 vs random, 그리고 지정한 기준 vs 나머지
    #
    # **기준 지표를 `top1_expected_*` 로 바꿉니다.** 표는 이미 기대 Top-1 로
    # 정렬하는데 유의성만 동점이 기울어진 `top1_success_*` 로 재면, 순위와 판정이
    # 서로 다른 지표를 가리킵니다. 게다가 기대값은 타겟마다 0/1 이 아니라 [0,1]
    # 실수라 **짝 차이의 분산이 작아져** 같은 타겟 수로 더 예민하게 봅니다.
    sample_rows = next((rs for rs in per_system.values() if rs), [])
    paired_key = (expected_key if sample_rows and expected_key in sample_rows[0]
                  else base_key)
    print(f'  (짝 비교 기준 지표: {paired_key})', flush=True)
    reference = args.reference if args.reference in summaries else None
    paired_rows = []
    for name in order:
        if name == 'random':
            continue
        found = paired_difference(per_system[name], per_system['random'], paired_key)
        if found:
            paired_rows.append({'a': name, 'b': 'random', **found})
    if reference:
        for name in order:
            if name == reference or name == 'random':
                continue          # random 은 위에서 이미 모두와 비교했습니다
            found = paired_difference(per_system[reference], per_system[name], paired_key)
            if found:
                paired_rows.append({'a': reference, 'b': name, **found})
    for row in paired_rows:
        row['metric'] = paired_key
    write_csv(out_dir / 'paired_tests.csv', paired_rows,
              ['a', 'b', 'metric', 'n_systems', 'mean_diff', 'paired_se', 'sigma',
               'significant_2sigma', 'wins', 'losses', 'ties'])

    # 포즈별 예측 (모델만)
    written = []
    for name, info in scorer_info.items():
        if info['kind'] == 'baseline' and not args.predictions_for_baselines:
            continue
        scores = scorers[name]
        pred = []
        for system_id, pose_ids in groups.items():
            usable = [p for p in pose_ids if p in scores]
            ranked = sorted(usable, key=lambda p: -scores[p])
            for rank, pose_id in enumerate(ranked, start=1):
                pred.append({'system_id': system_id, 'pose_id': pose_id,
                             'pred_score': round(scores[pose_id], 6),
                             'pred_rank': rank,
                             'sc_rmsd': round(labels[pose_id], 4)})
        # [파일 이름에 split 을 담습니다] 예전에는 test_predictions_ 로 고정돼 있어
        # `--split val` 로 돌리면 **진짜 test 예측 파일을 덮었습니다**(2026-11-26 에
        # 실제로 겪었습니다. 그 평가의 val 수치가 test 로 읽혔습니다).
        # 99_tools 의 분석 도구들이 이 이름을 읽으므로 그쪽도 함께 고쳤습니다.
        pred_name = f'{args.split}_predictions_{name}.csv'
        written.append(str(write_csv(out_dir / pred_name, pred,
                                     ['system_id', 'pose_id', 'pred_score', 'pred_rank',
                                      'sc_rmsd'])))

    # ── 화면 출력 ───────────────────────────────────────────────────────────
    print(f'  무작위 {random_value:.4f} · 상한 {oracle_value:.4f} · '
          f'폭 {headroom:.4f}', flush=True)
    print(f'  {"채점자":<20}{"Top-1":>8}{"기대":>8}{"동점":>6}{"이득":>8}{"폭의":>6}'
          f'{"Top-3":>8}{"rho":>7}{"rmsd":>6}{"2σ":>4}', flush=True)
    print('  (Top-1 = 동점을 CSV 순서로 깬 값 · 기대 = 동점을 무작위로 깼을 때의 '
          '기대값 · 동점 = 1위 동점 포즈 수)', flush=True)
    sigma_by_name = {r['a']: r for r in paired_rows if r['b'] == 'random'}
    for row in rows:
        sig = sigma_by_name.get(row['scorer'], {})
        mark = ('O' if sig.get('significant_2sigma') else '.') if sig else '-'
        # rho 가 타겟의 90% 미만에서만 정의됐으면 * 를 붙입니다. 다른 채점자의
        # rho 와 **같은 모집단이 아니라는 표시**입니다 (아래 각주 참고).
        rho_n, all_n = row.get('spearman_n'), row.get('n_systems')
        partial = '*' if (rho_n and all_n and rho_n < 0.9 * all_n) else ' '
        tg = f'{thresholds[0]:g}'.replace('.', 'p')
        print(f'  {row["scorer"]:<20}{row[f"top{topk[0]}_{tg}"]:>8.4f}'
              f'{row.get(f"top1_expected_{tg}", float("nan")):>8.4f}'
              f'{row.get("top_tie_size", float("nan")):>6.1f}'
              f'{str(row["gain_vs_random"]):>8}{str(row["share_of_headroom"]):>6}'
              f'{row.get(f"top{topk[1]}_{tg}", 0):>8.4f}'
              f'{row["spearman"]:>7.3f}{partial:<1}{row["top1_mean_rmsd"]:>5.2f}'
              f'{mark:>4}', flush=True)
    # 동점이 **어떻게** 생겼는지. 평균만으로는 "모든 타겟에 조금씩"과 "소수 타겟이
    # 전부 동점"을 구분할 수 없는데, 둘은 고치는 방법이 전혀 다릅니다.
    tie_rows = [r for r in rows if (r.get('top_tie_size') or 0) > 1.2
                and scorer_info[r['scorer']]['kind'] in ('model', 'ensemble')]
    if tie_rows:
        print('  --- 1위 동점이 어디서 오는가 (모델·앙상블) ---', flush=True)
        for r in tie_rows:
            print(f'    {r["scorer"]:<20} 평균 {r["top_tie_size"]:>5.1f} · '
                  f'중앙값 {r.get("top_tie_median", float("nan")):>4.1f} · '
                  f'동점 있는 타겟 {100 * (r.get("top_tie_share_gt1") or 0):>5.1f}%',
                  flush=True)
        print('    (중앙값도 크면 점수 분해능 문제 · 중앙값 1.0 이고 비율이 낮으면 '
              '소수 타겟이 퇴화한 것)', flush=True)
    if pose_model:
        print('  --- 1위 선택의 생산기 구성 (균등 = 각 25%) ---', flush=True)
        mixes = {}
        for name in order:
            if scorer_info[name]['kind'] not in ('model', 'ensemble'):
                continue
            mix = generator_mix(scorers[name], groups, pose_model, labels)
            mixes[name] = mix
            share = ' '.join(f'{g} {100 * v:4.1f}%' for g, v in mix['share'].items())
            hit = ' '.join(f'{g} {100 * v:4.1f}%' for g, v in mix['hit_rate'].items())
            print(f'    {name:<20} 고른 비율  {share}', flush=True)
            print(f'    {"":<20} 맞힌 비율  {hit}', flush=True)
        write_json(out_dir / 'generator_mix.json', mixes)
    if any((r.get('spearman_n') or 0) < 0.9 * (r.get('n_systems') or 1) for r in rows):
        print('  * rho 가 일부 타겟에서만 정의된 열입니다(타겟 안에서 값이 상수인 '
              '경우). 다른 줄의 rho 와 같은 모집단이 아니므로 크기를 비교하지 '
              '마세요. 자세한 수는 benchmark_comparison.csv 의 spearman_n.', flush=True)
    if reference:
        print(f'  --- {reference} 대비 짝 비교 ---', flush=True)
        for row in paired_rows:
            if row['a'] != reference:
                continue
            print(f'    vs {row["b"]:<18} 차이 {row["mean_diff"]:+.4f} '
                  f'± {row["paired_se"]:.4f} ({row["sigma"]:+.2f}σ) '
                  f'{"유의" if row["significant_2sigma"] else "유의하지 않음"} '
                  f'[승 {row["wins"]} 패 {row["losses"]} 무 {row["ties"]}]', flush=True)

    report = {
        'version': VERSION, 'status': 'OK',
        'run_utc': datetime.now(timezone.utc).isoformat(),
        'split': args.split, 'device': str(device),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'config_file': str(config_path),
        'systems': len(groups), 'poses': len(labels),
        # 어떤 모집단에서 잰 수치인지. 제외가 있었다면 다른 실행과 바로 비교하면 안 됩니다.
        'excluded_systems_file': args.exclude_systems,
        'excluded_systems_in_split': len(excluded_in_split),
        # gain_vs_random · share_of_headroom · 짝 검정이 어느 지표에서 나온 값인지.
        'gain_metric': expected_key if any(
            expected_key in s for s in summaries.values()) else base_key,
        'paired_metric': paired_key,
        'random_baseline': random_value, 'oracle': oracle_value, 'headroom': headroom,
        'thresholds': list(thresholds), 'topk': list(topk),
        'scorers': scorer_info,
        'summaries': summaries,
        'summaries_excluding_ambiguous': clean_summaries,
        'ambiguous_systems_excluded': len(ambiguous & set(groups)),
        'paired_tests': paired_rows,
        'files_written': written,
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'gt_used_for_scoring': False,
        'note': 'sc_rmsd 는 채점에만 썼습니다. 점수를 낼 때는 쓰이지 않았습니다.',
    }
    write_json(out_dir / 'eval_report.json', report)
    write_json(out_dir / 'RUN_COMPLETE.json',
               {'status': 'OK', 'split': args.split, 'systems': len(groups),
                'scorers': list(scorers), 'best': order[0] if order else None})
    print('=' * 78, flush=True)
    print(f'STATUS: OK  ({report["elapsed_seconds"]}초)', flush=True)
    print(f'산출물: {out_dir}', flush=True)
    print('=' * 78, flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument('--split-dir', type=Path, default=None,
                        help='train/val/test.csv 를 읽을 곳. 기본은 out/prepare_splits.')
    parser.add_argument('--out-name', default=None,
                        help='out/ 아래 산출물 폴더 이름. 기본은 evaluate_ranking.')
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--split', choices=('test', 'val'), default='test',
                        help='기본은 test. 개선을 시험할 때는 val 로 돌리세요.')
    parser.add_argument('--experiments', nargs='*', default=None,
                        help='채점할 실험 이름. 생략하면 설정의 eval.experiments')
    parser.add_argument('--exclude-systems', default=None,
                        help='이 파일에 적힌 system_id 를 평가에서 뺍니다. 한 줄에 하나인 '
                             '텍스트이거나, 첫 열이 system_id 인 CSV. 라벨이 구조를 '
                             '반영하지 못하는 시스템을 빼고 재기 위한 것입니다 '
                             '(LABEL_ISSUE.md 참고).')
    parser.add_argument('--amp-scoring', action='store_true',
                        help='채점도 AMP(bf16)로 합니다. 기본은 fp32 — bf16 은 분해능이 '
                             '모자라 포즈 수십 개를 같은 점수로 뭉개고, 그 동점이 '
                             'CSV 행 순서로 깨져 측정이 기울어집니다.')
    parser.add_argument('--no-generator-baselines', action='store_true',
                        help='생산기(model)별 기준선을 빼고 돌립니다.')
    parser.add_argument('--reference', default='gat_hybrid',
                        help='짝 비교의 기준 채점자')
    parser.add_argument('--baselines', choices=('all', 'default'), default='all',
                        help='all=global feature 전부를 기준선으로(부호는 train 에서 정함). '
                             'default=미리 적어둔 6개만')
    parser.add_argument('--direction-systems', type=int, default=200,
                        help='부호를 정할 때 쓸 train 타겟 수')
    parser.add_argument('--device', default=None)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--batch-targets', type=int, default=2,
                        help='한 배치에 넣을 타겟 수. 평가는 타겟당 포즈 100개입니다.')
    parser.add_argument('--max-edges', type=int, default=None)
    parser.add_argument('--verbose-every', type=int, default=50)
    parser.add_argument('--predictions-for-baselines', action='store_true',
                        help='기준선도 포즈별 예측 CSV 를 남깁니다(파일이 커집니다).')
    parser.add_argument('--seed', type=int, default=20261120)
    args = parser.parse_args()
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
