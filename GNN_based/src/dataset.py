#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""캐시된 포즈 그래프를 읽어 **타겟 단위 묶음**으로 배치를 만듭니다.

Step 2 가 만든 캐시에는 노드 피처와 좌표만 있고 **엣지는 없습니다.** 여기서 좌표로부터
그때그때 만듭니다. 그래야 `inter_edge_cutoff`·`intra_edge_cutoff` 를 바꿀 때 46만 포즈를
다시 전처리하지 않아도 됩니다.

**타겟 단위 묶음이 핵심입니다.** 이 과제는 "포즈 하나의 절대 점수"가 아니라 "같은 타겟의
포즈 100개 중 어느 것이 정답에 가까운가"를 맞히는 문제입니다. 그래서 배치를 포즈가 아니라
**타겟**으로 셉니다 — 한 배치에 타겟 `targets_per_batch` 개, 타겟마다 포즈
`poses_per_target` 개를 넣고, 손실은 **같은 타겟 안에서만** 계산합니다.

[GT 금지 규칙] `sc_rmsd` 는 손실과 평가에만 쓰이고 모델 입력 텐서에 들어가지 않습니다.
`group_key`(포켓 클러스터)도 마찬가지입니다 — 애초에 캐시에 넣지 않았습니다.
"""
import sys

sys.dont_write_bytecode = True

import csv
import math
import random
from pathlib import Path

import numpy as np
import torch

EDGE_TYPES = ('intra_ligand', 'intra_protein', 'inter')
NUM_EDGE_TYPES = len(EDGE_TYPES)


# ────────────────────────────────────────────────────────────────────────────
# 엣지 만들기
# ────────────────────────────────────────────────────────────────────────────

def rbf_expand(distances, num_rbf, rbf_min, rbf_max):
    """거리를 Gaussian Radial Basis Function 으로 펼칩니다."""
    centers = torch.linspace(rbf_min, rbf_max, num_rbf, device=distances.device)
    width = (rbf_max - rbf_min) / max(num_rbf, 1)
    return torch.exp(-((distances.unsqueeze(-1) - centers) / width) ** 2)


def build_edges(pos, is_ligand, intra_cutoff, inter_cutoff, num_rbf,
                rbf_min=0.0, rbf_max=6.0, max_edges=None):
    """좌표에서 엣지와 엣지 피처를 만듭니다.

    엣지는 두 종류입니다.
      - 분자 **안**(리간드끼리, 단백질끼리): `intra_cutoff`(기본 2.0Å). 공유결합 길이
        정도라 사실상 결합 그래프가 됩니다.
      - 단백질-리간드 **사이**: `inter_cutoff`(기본 5.0Å). 이 엣지들이 상호작용이고,
        readout 에서 이것만 합산합니다.

    돌려주는 값: (edge_index [2,E], edge_attr [E, num_rbf+3], is_inter [E] bool)
    """
    n = pos.shape[0]
    distance = torch.cdist(pos, pos)
    same_side = is_ligand.unsqueeze(0) == is_ligand.unsqueeze(1)
    no_self = ~torch.eye(n, dtype=torch.bool, device=pos.device)

    intra = same_side & no_self & (distance <= intra_cutoff)
    inter = (~same_side) & (distance <= inter_cutoff)
    keep = intra | inter
    src, dst = keep.nonzero(as_tuple=True)

    if max_edges is not None and src.numel() > max_edges:
        # 아주 빽빽한 계면에서 메모리가 터지지 않게 가까운 엣지부터 남깁니다.
        order = torch.argsort(distance[src, dst])[:max_edges]
        src, dst = src[order], dst[order]

    d = distance[src, dst]
    is_inter = is_ligand[src] != is_ligand[dst]
    both_ligand = is_ligand[src] & is_ligand[dst]
    type_index = torch.where(is_inter, 2, torch.where(both_ligand, 0, 1))
    type_onehot = torch.zeros(src.numel(), NUM_EDGE_TYPES, device=pos.device)
    type_onehot[torch.arange(src.numel(), device=pos.device), type_index] = 1.0

    edge_attr = torch.cat([rbf_expand(d, num_rbf, rbf_min, rbf_max), type_onehot], dim=-1)
    return torch.stack([src, dst], dim=0), edge_attr, is_inter


def edge_feature_dim(num_rbf):
    """엣지 피처 차원. 모델이 입력 크기를 정할 때 씁니다."""
    return num_rbf + NUM_EDGE_TYPES


# ────────────────────────────────────────────────────────────────────────────
# 데이터셋
# ────────────────────────────────────────────────────────────────────────────

class PoseGroupDataset(torch.utils.data.Dataset):
    """한 항목 = 타겟 하나와 그 포즈들.

    학습 때는 포즈 100개 중 `poses_per_target` 개를 무작위로 뽑고, 검증·평가 때는
    라벨이 있는 포즈 전부를 씁니다(설정의 `eval_poses_per_target`, 기본 100).

    `sc_rmsd` 가 없는 포즈는 아예 제외합니다 — 지도 신호도 없고 평가도 못 합니다.
    """

    def __init__(self, split_csv, cache_dir, graph_config, cache_module,
                 poses_per_target=None, scaler=None, seed=0, max_edges=None,
                 require_cache=True, limit_systems=None):
        self.cache_dir = Path(cache_dir)
        self.graph_config = graph_config
        self._cache_module = cache_module
        self.poses_per_target = poses_per_target
        self.seed = seed
        self.max_edges = max_edges
        self.reader = None                 # 워커마다 따로 엽니다(아래 _get_reader)

        self.mean = self.std = None
        if scaler is not None:
            self.mean = torch.tensor(scaler['mean'], dtype=torch.float32)
            self.std = torch.tensor(scaler['std'], dtype=torch.float32)

        groups = {}
        with Path(split_csv).open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                label = row.get('sc_rmsd', '')
                if label in ('', 'nan', 'None'):
                    continue               # 라벨 불명 — 학습에도 평가에도 못 씁니다
                groups.setdefault(row['system_id'], []).append(
                    (row['pose_id'], float(label)))
        self.poses_before_cache_filter = sum(len(v) for v in groups.values())
        if require_cache:
            # 캐시에 실제로 있는 포즈만 남깁니다. Step 2 에서 실패한 포즈가 있을 수 있습니다.
            probe = cache_module.CacheReader(self.cache_dir)
            try:
                available = set(probe.keys())
            finally:
                probe.close()
            groups = {s: [p for p in v if p[0] in available] for s, v in groups.items()}
        self.systems = sorted(s for s, v in groups.items() if v)
        self.all_systems_count = len(self.systems)
        if limit_systems:
            # **과소적합 진단용**입니다. 소수의 타겟만 주고 "외울 수는 있는가"를
            # 묻습니다. 학습 손실이 0 근처로 떨어지지 않으면 문제는 데이터나 손실이
            # 아니라 모델·배선·최적화 쪽에 있습니다. 정렬된 앞쪽에서 그대로 잘라
            # **같은 명령을 다시 내면 같은 타겟**이 뽑히게 합니다.
            self.systems = self.systems[:int(limit_systems)]
        self.groups = groups
        self.dropped_systems = sorted(s for s, v in groups.items() if not v)

    def _get_reader(self):
        if self.reader is None:
            self.reader = self._cache_module.CacheReader(self.cache_dir)
        return self.reader

    # ── 항목 ────────────────────────────────────────────────────────────────
    def __len__(self):
        return len(self.systems)

    def pose_count(self):
        return sum(len(self.groups[s]) for s in self.systems)

    def good_fraction(self, threshold=2.0):
        """시스템마다 '기준 안에 드는 포즈의 비율'. 학습 가중치 계산용입니다.

        **라벨을 보지만 학습 셋에서만 씁니다.** 어느 타겟을 더 자주 보여줄지 정하는
        용도이고, 모델 입력에도 추론에도 들어가지 않습니다.
        """
        return {s: sum(1 for _, r in self.groups[s] if r < threshold) / len(self.groups[s])
                for s in self.systems}

    def __getitem__(self, index):
        system_id = self.systems[index]
        poses = self.groups[system_id]
        if self.poses_per_target and len(poses) > self.poses_per_target:
            rng = random.Random((self.seed, index, torch.initial_seed() & 0xFFFF).__hash__())
            poses = rng.sample(poses, self.poses_per_target)
        reader = self._get_reader()
        items = []
        for pose_id, label in poses:
            items.append(self._to_graph(reader.get(pose_id), label))
        return {'system_id': system_id, 'graphs': items}

    def _to_graph(self, record, label):
        cfg = self.graph_config
        x = torch.from_numpy(record['x'].astype(np.float32))
        pos = torch.from_numpy(record['pos'].astype(np.float32))
        is_ligand = torch.from_numpy(record['is_ligand'].astype(np.bool_))
        edge_index, edge_attr, is_inter = build_edges(
            pos, is_ligand, cfg['intra_edge_cutoff'], cfg['inter_edge_cutoff'],
            cfg['num_rbf'], cfg.get('rbf_min', 0.0), cfg.get('rbf_max', 6.0),
            self.max_edges)
        globals_ = torch.from_numpy(np.asarray(record['global'], dtype=np.float32))
        # 결측 global feature 는 0 으로 둡니다. 정규화 후의 0 = 평균값이라는 뜻입니다.
        missing = ~torch.isfinite(globals_)
        globals_ = torch.nan_to_num(globals_, nan=0.0, posinf=0.0, neginf=0.0)
        if self.mean is not None:
            globals_ = (globals_ - self.mean) / self.std
            globals_ = torch.where(missing, torch.zeros_like(globals_), globals_)
        return {'x': x, 'pos': pos, 'is_ligand': is_ligand,
                'edge_index': edge_index, 'edge_attr': edge_attr, 'is_inter': is_inter,
                'global': globals_, 'sc_rmsd': torch.tensor(label, dtype=torch.float32),
                'pose_id': record['pose_id']}


def collate_groups(batch):
    """타겟 여러 개의 포즈들을 하나의 큰 그래프 배치로 잇습니다.

    `pose_batch` 는 노드가 어느 포즈에 속하는지, `group` 은 포즈가 어느 타겟에 속하는지
    가리킵니다. 손실은 `group` 으로 나눠 계산합니다.
    """
    xs, poss, ligs, eidx, eattr, inter, glb, rmsd = [], [], [], [], [], [], [], []
    pose_batch, group, pose_ids, system_ids = [], [], [], []
    node_offset = 0
    pose_index = 0
    for group_index, item in enumerate(batch):
        system_ids.append(item['system_id'])
        for g in item['graphs']:
            n = g['x'].shape[0]
            xs.append(g['x'])
            poss.append(g['pos'])
            ligs.append(g['is_ligand'])
            eidx.append(g['edge_index'] + node_offset)
            eattr.append(g['edge_attr'])
            inter.append(g['is_inter'])
            glb.append(g['global'])
            rmsd.append(g['sc_rmsd'])
            pose_batch.append(torch.full((n,), pose_index, dtype=torch.long))
            group.append(group_index)
            pose_ids.append(g['pose_id'])
            node_offset += n
            pose_index += 1
    return {
        'x': torch.cat(xs), 'pos': torch.cat(poss), 'is_ligand': torch.cat(ligs),
        'edge_index': torch.cat(eidx, dim=1), 'edge_attr': torch.cat(eattr),
        'is_inter': torch.cat(inter), 'pose_batch': torch.cat(pose_batch),
        'global': torch.stack(glb), 'sc_rmsd': torch.stack(rmsd),
        'group': torch.tensor(group, dtype=torch.long),
        'num_poses': pose_index, 'pose_ids': pose_ids, 'system_ids': system_ids,
    }


def move_to(batch, device):
    """배치를 장치로 옮깁니다(문자열 항목은 그대로 둡니다)."""
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out
