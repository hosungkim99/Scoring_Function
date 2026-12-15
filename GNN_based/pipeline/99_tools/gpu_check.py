#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""학습에 쓸 파이썬 환경이 쓸 만한지 점검합니다.

**왜 이 파일이 있나.** `vina_gpu` 환경의 PyTorch 는 CPU 전용 빌드(`torch.version.cuda`
가 None)라 GPU 학습이 안 됩니다. 서버에는 CUDA 빌드 환경이 여러 개 있으니 그중 하나를
쓰면 되는데, **어느 것이 되는지는 실제로 모델을 올려봐야** 압니다.
`torch.cuda.is_available()` 만 보고 넘어갔다가 두 번 뒤늦게 터졌습니다.

그래서 여기서는 끝까지 해봅니다 — 엣지 생성, GAT·EGNN forward, bf16 autocast,
손실, 역전파까지. 하나라도 걸리면 그 환경은 쓰면 안 됩니다.

실행 (한 줄씩, heredoc 없이):

    $SF_PY_PROTENIX pipeline/99_tools/gpu_check.py

환경 여러 개를 한 번에 보려면 셸 한 줄로:

    for E in protenix chai1 casp_eval; do echo "== $E"; \\
      $SF_ENV_ROOT/$E/bin/python pipeline/99_tools/gpu_check.py; done

종료 코드: 0 = 전부 통과(학습에 써도 됨), 1 = 쓸 수 없음.
"""
import sys

sys.dont_write_bytecode = True

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass

import argparse
import importlib.util
import os
import traceback
from pathlib import Path

NODE_FEATURES = 49          # graph_builder.NUM_FEATURES 와 같아야 합니다
NUM_RBF = 16
GLOBAL_DIM = 18


def find_work_dir(start=None):
    """src/ 를 가진 폴더를 위로 올라가며 찾습니다."""
    base = Path(start or __file__).resolve()
    for parent in [base] + list(base.parents):
        if (parent / 'src' / 'models.py').is_file():
            return parent
    raise RuntimeError('src/models.py 를 찾지 못했습니다. --work-dir 로 지정하세요.')


def load_module(work_dir, name):
    path = Path(work_dir) / 'src' / f'{name}.py'
    if not path.is_file():
        raise FileNotFoundError(f'{path} 가 없습니다.')
    spec = importlib.util.spec_from_file_location(f'gnn_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', type=Path, default=None)
    parser.add_argument('--poses', type=int, default=4, help='시험용 포즈 수')
    parser.add_argument('--nodes', type=int, default=150, help='포즈당 노드 수')
    parser.add_argument('--device', default=None, help='기본은 cuda, 없으면 실패로 봅니다')
    args = parser.parse_args()

    print(f'  python   : {sys.executable}')
    try:
        import numpy
        import torch
    except Exception as exc:
        print(f'  FAILED   : torch/numpy import 실패 — {type(exc).__name__}: {exc}')
        return 1

    print(f'  torch    : {torch.__version__} (built with CUDA {torch.version.cuda})')
    print(f'  numpy    : {numpy.__version__}')
    available = torch.cuda.is_available()
    print(f'  cuda     : available={available} count={torch.cuda.device_count()} '
          f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}')
    if torch.version.cuda is None:
        print('  FAILED   : CPU 전용 빌드입니다. GPU 학습에 쓸 수 없습니다.')
        return 1
    if not available:
        print('  FAILED   : CUDA 빌드지만 장치를 못 잡았습니다. '
              'sbatch/srun 으로 --gres=gpu:RTX4090:1 을 요청했는지 확인하세요.')
        return 1
    print(f'  device   : {torch.cuda.get_device_name(0)} · '
          f'capability {".".join(str(c) for c in torch.cuda.get_device_capability(0))} · '
          f'bf16 {torch.cuda.is_bf16_supported()}')

    try:
        work_dir = args.work_dir or find_work_dir()
        dataset = load_module(work_dir, 'dataset')
        models = load_module(work_dir, 'models')
        losses = load_module(work_dir, 'losses')
    except Exception as exc:
        print(f'  FAILED   : src 모듈을 불러오지 못했습니다 — {type(exc).__name__}: {exc}')
        return 1
    print(f'  work_dir : {work_dir}')

    device = torch.device(args.device or 'cuda')
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # 실제 모양을 흉내낸 배치 하나를 만듭니다(노드 150, 리간드 20, global 18).
    try:
        graphs = []
        for index in range(args.poses):
            n = args.nodes
            pos = torch.randn(n, 3) * 4.0
            is_ligand = torch.zeros(n, dtype=torch.bool)
            is_ligand[:20] = True
            edge_index, edge_attr, is_inter = dataset.build_edges(
                pos, is_ligand, 2.0, 5.0, NUM_RBF)
            graphs.append({
                'x': torch.randn(n, NODE_FEATURES), 'pos': pos, 'is_ligand': is_ligand,
                'edge_index': edge_index, 'edge_attr': edge_attr, 'is_inter': is_inter,
                'global': torch.randn(GLOBAL_DIM),
                'sc_rmsd': torch.tensor(0.5 + index, dtype=torch.float32),
                'pose_id': f'probe|m|1|{index}'})
        batch = dataset.move_to(
            dataset.collate_groups([{'system_id': 'probe', 'graphs': graphs}]), device)
        print(f'  batch    : 노드 {batch["x"].shape[0]} · 엣지 {batch["edge_index"].shape[1]} '
              f'· 포즈 {batch["num_poses"]} · 엣지피처 {batch["edge_attr"].shape[1]}')
    except Exception as exc:
        print(f'  FAILED   : 배치 생성 — {type(exc).__name__}: {exc}')
        traceback.print_exc()
        return 1

    edge_dim = dataset.edge_feature_dim(NUM_RBF)
    loss_fn = losses.HybridPoseLoss(0.5, 2.0, 1.0)
    ok = True
    for model_type in ('distance_gat', 'egnn'):
        try:
            model = models.build_model({'model_type': model_type}, NODE_FEATURES,
                                       edge_dim, GLOBAL_DIM).to(device)
            with torch.autocast(device_type='cuda', dtype=amp_dtype):
                scores = model(batch)
            total, parts = loss_fn(scores.float(), batch['sc_rmsd'], batch['group'])
            total.backward()
            grads = sum(float(p.grad.abs().sum()) for p in model.parameters()
                        if p.grad is not None)
            if not (grads > 0):
                raise RuntimeError('역전파 후 기울기가 0 입니다.')
            print(f'    {model_type:<13} OK   파라미터 '
                  f'{models.count_parameters(model):>9,} · loss {parts["loss"]:.4f} '
                  f'· AMP {amp_dtype}')
        except Exception as exc:
            ok = False
            print(f'    {model_type:<13} FAILED — {type(exc).__name__}: {str(exc)[:200]}')

    if ok:
        peak = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        print(f'  결론     : 이 환경을 학습에 써도 됩니다 (최대 VRAM {peak:.0f} MiB / '
              f'포즈 {args.poses}개 기준)')
    else:
        print('  결론     : 이 환경은 쓸 수 없습니다.')
    return 0 if ok else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(1)
