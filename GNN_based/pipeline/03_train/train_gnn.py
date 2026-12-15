#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 — 포즈 점수 모델 학습.

실행 스크립트는 **한 벌뿐**입니다. 어떤 모델을 학습할지는 `--config` 가 정합니다.

    python train_gnn.py --config configs/gat_hybrid.yaml
    python train_gnn.py --config configs/gat_pure.yaml
    python train_gnn.py --config configs/egnn_hybrid.yaml

산출물은 `out/train_gnn/<exp_name>/` 에 실험별로 격리됩니다. 새 모델을 시험할 때는
이 파일을 복사하지 말고 `src/models.py` 에 클래스를 더하고 `configs/` 에 YAML 한 장을
만드세요.

**검증 지표는 Top-1 성공률입니다**(손실이 아닙니다). 손실이 줄어도 1등을 못 고르면
쓸모가 없고, 우리가 실제로 평가받는 것은 1등의 품질이기 때문입니다.

[GT 금지 규칙] `sc_rmsd` 는 손실과 지표 계산에만 들어갑니다. 모델에 넘기는 배치에는
노드 피처·좌표·엣지·global feature 만 있습니다.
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

VERSION = 'train_gnn_1.0.0'
OUT_NAME = 'train_gnn'
FEATURE_STAGE = 'extract_features'
SPLIT_STAGE = 'prepare_splits'
DEFAULT_WORK_DIR = Path(os.environ.get(
    'SF_WORK_DIR',
    str(Path(__file__).resolve().parents[2])))

_WRITE_ROOT = None


def _guard_write(path):
    """쓰기 대상이 WORK_DIR 안인지 검사합니다."""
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


def dump_simple_yaml(value, indent=0):
    """설정 사본을 YAML 로 적습니다(중첩 매핑·스칼라·목록만, 읽기용)."""
    pad = '  ' * indent
    lines = []
    for key, item in value.items():
        if isinstance(item, dict):
            lines.append(f'{pad}{key}:')
            lines.append(dump_simple_yaml(item, indent + 1))
        elif isinstance(item, (list, tuple)):
            lines.append(f'{pad}{key}:')
            lines.extend(f'{pad}  - {v}' for v in item)
        elif item is None:
            lines.append(f'{pad}{key}: null')
        elif isinstance(item, bool):
            lines.append(f'{pad}{key}: {str(item).lower()}')
        else:
            lines.append(f'{pad}{key}: {item}')
    return '\n'.join(l for l in lines if l)


def load_src_module(name):
    """WORK_DIR/src/<name>.py 를 위로 올라가며 찾아 불러옵니다."""
    found = next((d / 'src' / f'{name}.py' for d in Path(__file__).resolve().parents
                  if (d / 'src' / f'{name}.py').is_file()), None)
    if found is None:
        raise RuntimeError(f'src/{name}.py 를 찾지 못했습니다.')
    spec = importlib.util.spec_from_file_location(f'gnn_src_{name}', found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config_module():
    """설정 파서는 prepare_splits.py 의 것을 그대로 씁니다(extends 포함)."""
    found = next((d / 'pipeline' / '01_split' / 'prepare_splits.py'
                  for d in Path(__file__).resolve().parents
                  if (d / 'pipeline' / '01_split' / 'prepare_splits.py').is_file()), None)
    if found is None:
        raise RuntimeError('pipeline/01_split/prepare_splits.py 를 찾지 못했습니다.')
    spec = importlib.util.spec_from_file_location('gnn_prepare_splits', found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MONITOR_ALIASES = {
    # 기본값(val_top1_success)은 **잡음이 눈금의 4배**라 조기 종료가 잡음을 보고
    # 끊습니다. val_top1_quality 는 타겟마다 연속값이라 그 문제가 없습니다.
    'val_top1_quality': 'top1_quality',
    'val_top1_success': 'top1_success_2',
    'val_top1_success_2': 'top1_success_2',
    'val_top1_success_1': 'top1_success_1',
    'val_spearman': 'spearman',
}


def resolve_monitor(name):
    """설정의 monitor 이름을 지표 키로 바꿉니다. 클수록 좋은 지표만 씁니다."""
    key = MONITOR_ALIASES.get(name, name)
    if key.startswith('val_'):
        key = key[4:]
    return key


# ────────────────────────────────────────────────────────────────────────────
# 학습 / 평가
# ────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, loss_fn, optimizer, device, amp_dtype, accum_steps,
              dataset_module, log_every=50):
    """한 epoch 학습. 돌려주는 값은 손실 평균입니다."""
    import torch
    model.train()
    totals = {'loss': 0.0, 'loss_ranking': 0.0, 'loss_regression': 0.0,
              'loss_listwise': 0.0, 'loss_success': 0.0}
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    for step, batch in enumerate(loader, start=1):
        batch = dataset_module.move_to(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp_dtype is not None):
            scores = model(batch)
            loss, parts = loss_fn(scores.float(), batch['sc_rmsd'], batch['group'])
        (loss / accum_steps).backward()
        if step % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for key in totals:
            totals[key] += parts[key]
        seen += 1
        if log_every and step % log_every == 0:
            rate = step / max(1e-9, time.perf_counter() - started)
            print(f'    step {step}/{len(loader)} · loss {totals["loss"] / seen:.4f} '
                  f'· {rate:.1f} batch/s', flush=True)
    if seen % accum_steps:                       # 남은 기울기를 흘리지 않습니다
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {k: v / max(seen, 1) for k, v in totals.items()}


def evaluate(model, loader, device, amp_dtype, dataset_module, losses_module,
             topk, thresholds, collect=False):
    """검증·평가. **타겟마다** 지표를 내고 타겟 단위로 평균합니다."""
    import torch
    model.eval()
    rows, predictions = [], []
    with torch.no_grad():
        for batch in loader:
            batch = dataset_module.move_to(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                scores = model(batch)
            scores = scores.float().cpu().numpy()
            rmsd = batch['sc_rmsd'].cpu().numpy()
            group = batch['group'].cpu().numpy()
            for g, system_id in enumerate(batch['system_ids']):
                mask = group == g
                if mask.sum() == 0:
                    continue
                row = losses_module.system_metrics(scores[mask], rmsd[mask],
                                                   topk=topk, thresholds=thresholds)
                row['system_id'] = system_id
                rows.append(row)
                if collect:
                    ids = [pid for pid, keep in zip(batch['pose_ids'], mask) if keep]
                    order = (-scores[mask]).argsort(kind='mergesort')
                    rank = {int(i): r + 1 for r, i in enumerate(order)}
                    for i, pid in enumerate(ids):
                        predictions.append({'system_id': system_id, 'pose_id': pid,
                                            'pred_score': float(scores[mask][i]),
                                            'pred_rank': rank[i],
                                            'sc_rmsd': float(rmsd[mask][i])})
    summary = losses_module.aggregate_metrics(rows, topk=topk, thresholds=thresholds)
    return summary, rows, predictions


# ────────────────────────────────────────────────────────────────────────────
# 본 실행
# ────────────────────────────────────────────────────────────────────────────

def build_target_weights(dataset, boost, max_good, threshold=2.0):
    """어려운 타겟을 더 자주 뽑기 위한 타겟별 가중치.

    왜 이게 필요한가. 실패 분석에서 학습이 쉬운 타겟에 지배당하고 있었습니다.

        좋은 포즈가 과반인 타겟   286개 중 279 적중   97.5%
        좋은 포즈가 소수인 타겟    84개 중  32 적중   38.1%

    과반 타겟은 합의도만 따라가도 97.5% 맞습니다. 그게 학습 타겟의 약 67% 라서,
    **모델이 3D 그래프를 볼 이유가 없었습니다.** 상한까지 남은 거리는 거의 전부
    소수 구간에 있는데, 거기서는 합의도가 틀린 쪽을 가리킵니다.

    왜 '비율에 반비례'가 아니라 '띠'인가. 좋은 포즈가 **하나도 없는** 타겟은 비율이
    0 이라 반비례로 주면 가중치가 가장 커지는데, 그 타겟들은 무엇을 골라도 틀리므로
    가르칠 것이 없습니다. 그래서 `0 < 비율 <= max_good` 인 띠에만 가중치를 줍니다.
    """
    fractions = dataset.good_fraction(threshold)
    weights = [1.0 + (boost if 0.0 < fractions[s] <= max_good else 0.0)
               for s in dataset.systems]
    hard = sum(1 for w in weights if w > 1.0)
    total = sum(weights)
    print(f'  어려운 타겟: {hard:,} / {len(weights):,} '
          f'({100 * hard / max(len(weights), 1):.1f}%) · 가중치 {1 + boost:g}배 '
          f'-> 뽑히는 비중 {100 * hard * (1 + boost) / max(total, 1e-9):.1f}%', flush=True)
    return weights


def build_loader(dataset, batch_size, shuffle, num_workers, dataset_module, sampler=None):
    import torch
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size,
        shuffle=(shuffle and sampler is None), sampler=sampler,
        num_workers=num_workers,
        collate_fn=dataset_module.collate_groups, pin_memory=True,
        drop_last=False, persistent_workers=bool(num_workers))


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

    exp_name = args.exp_name or config.get('exp_name')
    if not exp_name:
        raise ValueError('exp_name 이 없습니다. 실험용 config(gat_hybrid.yaml 등)를 쓰세요.')

    out_dir = safe_mkdir(work_dir / 'out' / OUT_NAME / exp_name)
    safe_mkdir(work_dir / 'cache')
    os.environ['XDG_CACHE_HOME'] = str(work_dir / 'cache')
    # TMPDIR 을 WORK_DIR 아래로 돌리지 않습니다. DataLoader 워커가 만드는 유닉스 소켓
    # 경로가 108바이트 한계를 넘어 `OSError: AF_UNIX path too long` 으로 죽습니다
    # (WORK_DIR 경로만 88자입니다). 소켓은 짧은 로컬 경로를 써야 합니다.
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

    seed = int(args.seed if args.seed is not None else cfg(config, 'split', 'seed', default=0))
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))

    print('=' * 78, flush=True)
    print(f'STEP 3 — 학습  [{exp_name}]', flush=True)
    print('=' * 78, flush=True)
    # 어떤 torch 가 실제로 로드됐는지 남깁니다. python_bin 과 다른 환경의 torch 가
    # PYTHONPATH 를 타고 들어오는 일이 있어, 경로를 눈으로 확인할 수 있게 합니다.
    print(f'  python   : {sys.executable}', flush=True)
    print(f'  torch    : {torch.__version__} (CUDA {torch.version.cuda}) '
          f'<- {torch.__file__}', flush=True)
    print('=' * 78, flush=True)

    # ── 입력 ────────────────────────────────────────────────────────────────
    split_dir = args.split_dir or (work_dir / 'out' / SPLIT_STAGE)
    feature_dir = work_dir / 'out' / FEATURE_STAGE
    spec_path = feature_dir / 'graph_spec.json'
    if not spec_path.is_file():
        raise FileNotFoundError(f'Step 2 산출물이 없습니다: {spec_path}')
    graph_spec = json.loads(spec_path.read_text(encoding='utf-8'))
    scaler = pickle.loads((feature_dir / 'feature_scaler.pkl').read_bytes())

    graph_config = {
        'inter_edge_cutoff': float(cfg(config, 'graph', 'inter_edge_cutoff', default=5.0)),
        'intra_edge_cutoff': float(cfg(config, 'graph', 'intra_edge_cutoff', default=2.0)),
        'num_rbf': int(cfg(config, 'graph', 'num_rbf', default=16)),
        'rbf_min': float(cfg(config, 'graph', 'rbf_min', default=0.0)),
        'rbf_max': float(cfg(config, 'graph', 'rbf_max', default=6.0)),
    }
    train_cfg = config.get('train', {}) or {}
    loss_cfg = config.get('loss', {}) or {}
    model_cfg = config.get('model', {}) or {}
    eval_cfg = config.get('eval', {}) or {}
    topk = tuple(int(k) for k in eval_cfg.get('topk', (1, 3, 5)))
    thresholds = tuple(float(t) for t in eval_cfg.get('success_thresholds', (2.0, 1.0)))

    poses_per_target = int(args.poses_per_target or train_cfg.get('poses_per_target', 16))
    targets_per_batch = int(args.targets_per_batch or train_cfg.get('targets_per_batch', 4))
    accum_steps = int(train_cfg.get('grad_accum_steps', 2))
    eval_poses = int(train_cfg.get('eval_poses_per_target', 100))
    eval_batch = int(args.eval_targets_per_batch or max(1, targets_per_batch // 2))
    epochs = int(args.epochs or train_cfg.get('epochs', 40))
    patience = int(train_cfg.get('early_stop_patience', 8))
    # **min_epochs 이전에는 인내심을 세지 않습니다.** 지금까지 전 실험이 9~16
    # epoch 에서 끊겼는데, cosine 스케줄은 T_max=40 기준이라 그 지점의 학습률이
    # 아직 초기의 88%(9 epoch)·66%(16 epoch)였습니다. **저학습률 정제 구간을 한
    # 번도 못 본 채 끝난 것**이고, 갱신 횟수도 설계값의 22% 뿐이었습니다.
    min_epochs = int(train_cfg.get('min_epochs', 0) or 0)
    monitor = resolve_monitor(train_cfg.get('monitor', 'val_top1_success'))
    print(f'  선택   : {monitor} 기준 · 인내심 {patience}'
          + (f' · {min_epochs} epoch 까지는 끊지 않음' if min_epochs else ''), flush=True)

    # 과소적합 진단: 타겟 수를 줄여 "외울 수는 있는가"를 봅니다. 0/None 이면 전부.
    limit_train = int(args.limit_train_systems or train_cfg.get('limit_train_systems') or 0)
    limit_val = int(args.limit_val_systems or train_cfg.get('limit_val_systems') or 0)

    def make_dataset(split, per_target, limit=0):
        return dataset_module.PoseGroupDataset(
            split_dir / f'{split}.csv', feature_dir, graph_config, cache_module,
            poses_per_target=per_target, scaler=scaler, seed=seed,
            max_edges=args.max_edges, limit_systems=limit or None)

    train_set = make_dataset('train', poses_per_target, limit_train)
    val_set = make_dataset('val', eval_poses, limit_val)
    if limit_train or limit_val:
        print('  [진단 모드] 타겟 수를 줄였습니다 — 이 실행의 수치는 '
              '다른 실험과 비교하지 마세요.', flush=True)
    print(f'  train : 타겟 {len(train_set):,} · 포즈 {train_set.pose_count():,}', flush=True)
    print(f'  val   : 타겟 {len(val_set):,} · 포즈 {val_set.pose_count():,}', flush=True)
    if not len(train_set) or not len(val_set):
        raise RuntimeError('학습 또는 검증 타겟이 0개입니다. Step 2 캐시를 확인하세요.')

    boost = float(train_cfg.get('hard_target_boost', 0.0) or 0.0)
    sampler = None
    if boost > 0:
        weights = build_target_weights(
            train_set, boost, float(train_cfg.get('hard_target_max_good', 0.5) or 0.5),
            float(cfg(config, 'label', 'near_native_threshold', default=2.0)))
        # num_samples 를 타겟 수로 두어 **epoch 길이를 그대로** 유지합니다. 그래야
        # gat_recipe 와 806 step 으로 같은 조건에서 비교됩니다.
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, num_samples=len(train_set), replacement=True)

    train_loader = build_loader(train_set, targets_per_batch, True, args.num_workers,
                                dataset_module, sampler)
    val_loader = build_loader(val_set, eval_batch, False, args.num_workers, dataset_module)

    # ── 모델 ────────────────────────────────────────────────────────────────
    # --device cpu 를 명시하면 일부러 CPU 로 돌리겠다는 뜻이므로 검사를 건너뜁니다.
    # (러너가 --require-cuda 를 항상 붙이기 때문에 이 예외가 없으면 CPU 로 못 돕니다.)
    want_cpu = (args.device or '').lower().startswith('cpu')
    if args.require_cuda and not want_cpu and not torch.cuda.is_available():
        # is_available() 는 실패 이유를 삼킵니다. 진짜 오류를 끄집어내 함께 보여줍니다.
        detail = []
        try:
            detail.append(f'device_count={torch.cuda.device_count()}')
        except Exception as exc:
            detail.append(f'device_count 실패: {type(exc).__name__}: {exc}')
        for var in ('CUDA_VISIBLE_DEVICES', 'SLURM_JOB_ID', 'SLURMD_NODENAME',
                    'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS'):
            detail.append(f'{var}={os.environ.get(var)}')
        try:
            torch.cuda.init()
        except Exception as exc:
            detail.append(f'cuda.init(): {type(exc).__name__}: {exc}')
        try:
            import ctypes
            lib = ctypes.CDLL('libcuda.so.1')
            count = ctypes.c_int()
            rc = lib.cuInit(0)
            detail.append(f'cuInit rc={rc}')
            if rc == 0:
                lib.cuDeviceGetCount(ctypes.byref(count))
                detail.append(f'cuDeviceGetCount={count.value}')
        except Exception as exc:
            detail.append(f'libcuda: {type(exc).__name__}: {exc}')
        print('CUDA 진단: ' + ' | '.join(str(d) for d in detail), file=sys.stderr, flush=True)
        raise RuntimeError(
            'CUDA 를 쓸 수 없습니다. --require-cuda 로 요청했으므로 중단합니다.\n'
            '  - sbatch 로 제출했나요? 로그인 노드에는 GPU 가 없습니다.\n'
            '  - --gres=gpu:RTX4090:1 로 GPU 종류를 고정했나요? normal 파티션에는 '
            'RTX4090(sm_89)과 Blackwell(sm_120)이 섞여 있고, 후자는 이 PyTorch 가 '
            '쓰지 못합니다.\n'
            '  - 다른 학습 작업이 같은 GPU 를 이미 쓰고 있지 않나요? GPU 가 exclusive '
            '모드면 두 작업이 같은 장치를 잡을 수 없습니다. 실험은 하나씩 돌리세요.\n'
            '  - 일부러 CPU 로 돌리려면 --device cpu 를 주세요.\n'
            '  위의 "CUDA 진단:" 줄에 실제 실패 원인이 있습니다.')
    device = torch.device(args.device if args.device
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    node_dim = int(graph_spec['num_node_features'])
    edge_dim = dataset_module.edge_feature_dim(graph_config['num_rbf'])
    global_dim = len(graph_spec.get('global_feature_columns', []))
    model = models_module.build_model(model_cfg, node_dim, edge_dim, global_dim).to(device)

    use_amp = bool(train_cfg.get('use_amp', True)) and device.type == 'cuda'
    amp_dtype = None
    if use_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f'  모델  : {model_cfg.get("model_type")} · 파라미터 '
          f'{models_module.count_parameters(model):,} · global 가지 '
          f'{"사용" if model.global_encoder is not None else "미사용"}', flush=True)
    gpu_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else '-'
    print(f'  장치  : {device} ({gpu_name}) · AMP {amp_dtype if amp_dtype else "끔"}',
          flush=True)
    print(f'  배치  : 타겟 {targets_per_batch} x 포즈 {poses_per_target} '
          f'x 누적 {accum_steps} = 실효 {targets_per_batch * accum_steps} 타겟', flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get('learning_rate', 3.0e-4)),
        weight_decay=float(train_cfg.get('weight_decay', 1.0e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=float(train_cfg.get('min_lr', 1.0e-6)))
    loss_fn = losses_module.HybridPoseLoss(
        margin_scale=float(loss_cfg.get('margin_scale', 0.5)),
        gaussian_sigma=float(loss_cfg.get('gaussian_sigma', 2.0)),
        reg_loss_weight=float(loss_cfg.get('reg_loss_weight', 1.0)),
        rmsd_cap=loss_cfg.get('rmsd_cap', 8.0),
        listwise_weight=float(loss_cfg.get('listwise_weight', 0.0) or 0.0),
        listwise_temperature=float(loss_cfg.get('listwise_temperature', 0.5) or 0.5),
        success_weight=float(loss_cfg.get('success_weight', 0.0) or 0.0),
        success_threshold=float(loss_cfg.get('success_threshold', 2.0) or 2.0))
    extra = [f'{name} x{weight:g}' for name, weight in
             (('listwise', loss_fn.listwise_weight), ('success', loss_fn.success_weight))
             if weight]
    print(f'  손실: ranking + {loss_fn.reg_loss_weight:g} x regression'
          + (' + ' + ' + '.join(extra) if extra else '')
          + (f'  (listwise T={loss_fn.listwise_temperature:g})'
             if loss_fn.listwise_weight else ''), flush=True)

    # ── 학습 ────────────────────────────────────────────────────────────────
    history, best_value, best_epoch, bad_epochs = [], -float('inf'), -1, 0
    history_fields = None
    print('-' * 78, flush=True)
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        losses = run_epoch(model, train_loader, loss_fn, optimizer, device, amp_dtype,
                           accum_steps, dataset_module, args.log_every)
        metrics, _, _ = evaluate(model, val_loader, device, amp_dtype, dataset_module,
                                 losses_module, topk, thresholds)
        scheduler.step()
        value = metrics.get(monitor, float('nan'))
        improved = value == value and value > best_value
        if improved:
            best_value, best_epoch, bad_epochs = value, epoch, 0
            torch.save({'model': model.state_dict(), 'epoch': epoch,
                        'monitor': monitor, 'value': value,
                        'model_config': model_cfg, 'node_dim': node_dim,
                        'edge_dim': edge_dim, 'global_dim': global_dim,
                        'graph_config': graph_config},
                       _guard_write(out_dir / 'best_model.pt'))
        else:
            bad_epochs += 1
        row = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'],
               **{f'train_{k}': v for k, v in losses.items()},
               **{f'val_{k}': v for k, v in metrics.items()},
               'seconds': round(time.perf_counter() - epoch_started, 1),
               'is_best': int(improved)}
        history.append(row)
        history_fields = list(row)
        with _guard_write(out_dir / 'training_history.csv').open(
                'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=history_fields)
            writer.writeheader()
            for r in history:
                writer.writerow({k: r.get(k, '') for k in history_fields})
        gain = (metrics.get('top1_success_2', float('nan'))
                - metrics.get('random_2', float('nan')))
        print(f'  epoch {epoch:>3}/{epochs} · loss {losses["loss"]:.4f} '
              f'(rank {losses["loss_ranking"]:.4f} / reg {losses["loss_regression"]:.4f}'
              + (f' / list {losses["loss_listwise"]:.4f}' if loss_fn.listwise_weight else '')
              + (f' / succ {losses["loss_success"]:.4f}' if loss_fn.success_weight else '')
              + ') '
              f'· val Top-1 {metrics.get("top1_success_2", float("nan")):.4f} '
              f'(무작위 {metrics.get("random_2", float("nan")):.4f} '
              f'/ 상한 {metrics.get("oracle_2", float("nan")):.4f} '
              f'/ 이득 {gain:+.4f}) '
              f'· Top-1 rmsd {metrics.get("top1_mean_rmsd", float("nan")):.3f} '
              f'· rho {metrics.get("spearman", float("nan")):.3f} '
              f'· {row["seconds"]}s{"  <- best" if improved else ""}', flush=True)
        if bad_epochs >= patience and epoch >= min_epochs:
            print(f'  조기 종료: {patience} epoch 동안 {monitor} 가 나아지지 않았습니다.',
                  flush=True)
            break

    torch.save({'model': model.state_dict(), 'epoch': len(history),
                'model_config': model_cfg, 'node_dim': node_dim,
                'edge_dim': edge_dim, 'global_dim': global_dim,
                'graph_config': graph_config},
               _guard_write(out_dir / 'last_model.pt'))
    _guard_write(out_dir / 'config_used.yaml').write_text(
        f'# {exp_name} 에 실제로 쓰인 설정 (상속 해석 후)\n'
        f'# 원본: {config_path}\n' + dump_simple_yaml(config) + '\n', encoding='utf-8')

    best = next((r for r in history if r['epoch'] == best_epoch), {})
    report = {
        'version': VERSION, 'exp_name': exp_name,
        'status': 'OK' if best_epoch > 0 else 'CHECK_REQUIRED',
        'run_utc': datetime.now(timezone.utc).isoformat(),
        'config_file': str(config_path),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'device': str(device), 'amp_dtype': str(amp_dtype),
        'model': {**model_cfg, 'parameters': models_module.count_parameters(model),
                  'node_dim': node_dim, 'edge_dim': edge_dim, 'global_dim': global_dim},
        'data': {'train_systems': len(train_set), 'train_poses': train_set.pose_count(),
                 'val_systems': len(val_set), 'val_poses': val_set.pose_count(),
                 'graph_cache': str(feature_dir)},
        'batching': {'targets_per_batch': targets_per_batch,
                     'poses_per_target': poses_per_target,
                     'grad_accum_steps': accum_steps,
                     'eval_poses_per_target': eval_poses},
        'monitor': monitor, 'best_epoch': best_epoch, 'best_value': best_value,
        'epochs_run': len(history),
        'best_metrics': {k: v for k, v in best.items() if k.startswith('val_')},
        'elapsed_seconds': round(time.perf_counter() - started, 2),
        'gt_used_as_input': False,
        'note': 'sc_rmsd 는 손실과 지표에만 쓰였습니다. 모델 입력에 들어가지 않았습니다.',
    }
    write_json(out_dir / 'train_report.json', report)
    write_json(out_dir / 'RUN_COMPLETE.json',
               {'status': report['status'], 'exp_name': exp_name,
                'best_epoch': best_epoch, 'monitor': monitor, 'best_value': best_value,
                'epochs_run': len(history)})

    print('=' * 78, flush=True)
    print(f'STATUS: {report["status"]} · best epoch {best_epoch} · '
          f'{monitor} {best_value:.4f}  ({report["elapsed_seconds"]}초)', flush=True)
    print(f'산출물: {out_dir}', flush=True)
    print('=' * 78, flush=True)
    return 0 if report['status'] == 'OK' else 2


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument('--split-dir', type=Path, default=None,
                        help='train/val/test.csv 를 읽을 곳. 기본은 out/prepare_splits. '
                             '고정 분할로 돌릴 때 out/prepare_splits_frozen 을 준다.')
    parser.add_argument('--config', type=Path, default=None,
                        help='실험 설정. 예: configs/gat_hybrid.yaml')
    parser.add_argument('--exp-name', default=None, help='설정의 exp_name 을 덮어씁니다.')
    parser.add_argument('--device', default=None, help='cuda / cuda:0 / cpu')
    parser.add_argument('--require-cuda', action='store_true',
                        help='CUDA 를 못 쓰면 조용히 CPU 로 떨어지지 않고 멈춥니다. 러너가 항상 붙입니다.')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--poses-per-target', type=int, default=None)
    parser.add_argument('--targets-per-batch', type=int, default=None)
    parser.add_argument('--eval-targets-per-batch', type=int, default=None,
                        help='검증은 타겟당 포즈가 100개라 더 작게 잡습니다(기본: 학습의 절반).')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--max-edges', type=int, default=None,
                        help='포즈 한 개의 엣지 상한. 빽빽한 계면에서 메모리 보호용.')
    parser.add_argument('--limit-train-systems', type=int, default=None,
                        help='학습 타겟을 이 개수로 줄입니다(과소적합 진단용). '
                             '소수를 외우지도 못하면 손실이 아니라 모델 쪽 문제입니다.')
    parser.add_argument('--limit-val-systems', type=int, default=None,
                        help='검증 타겟을 이 개수로 줄입니다. 진단 모드에서 epoch 당 '
                             '검증 시간을 줄이기 위한 것입니다.')
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
