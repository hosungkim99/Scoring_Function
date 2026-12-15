#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""포즈 점수 모델 — Distance-aware GAT 과 EGNN.

둘 다 같은 뼈대입니다. 다른 것은 **메시지 패싱 방식뿐**입니다.

    노드 임베딩  ->  L 층 메시지 패싱  ->  상호작용 엣지 readout  ->  (+ global feature)  ->  점수

**readout 이 `inter_edge_sum` 인 이유.** 포즈의 좋고 나쁨은 단백질과 리간드가 **어떻게
맞물렸는가**에 달려 있습니다. 노드를 전부 평균 내면 "포켓이 어떻게 생겼나"가 지배하고,
그건 같은 타겟의 100개 포즈에서 거의 같습니다 — 변별력이 없습니다. 그래서 단백질-리간드
**사이 엣지만** 임베딩해 합산합니다. 합(mean 이 아니라 sum)인 이유는 접촉이 많을수록
결합이 좋다는 신호를 살리기 위해서입니다.

**`use_global_features: false`(gat_pure) 일 때** global 가지를 통째로 끕니다. 0 으로
채우는 게 아니라 아예 연결하지 않습니다 — 그래야 "3D 그래프만으로 어디까지 가는가"가
정직하게 측정됩니다.

[GT 금지 규칙] 입력은 노드 피처·좌표·엣지·global feature 뿐입니다. `sc_rmsd` 는 들어오지
않습니다.
"""
import sys

sys.dont_write_bytecode = True

import torch
import torch.nn as nn


def scatter_sum(src, index, dim_size):
    """index 를 따라 더합니다(PyG 없이도 돌도록 직접 구현)."""
    shape = (dim_size,) + src.shape[1:]
    out = torch.zeros(shape, dtype=src.dtype, device=src.device)
    return out.index_add_(0, index, src)


def mlp(sizes, dropout=0.0, final_activation=False):
    """선형층 묶음. 마지막 층 뒤 활성화는 선택입니다."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or final_activation:
            layers.append(nn.SiLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


# ────────────────────────────────────────────────────────────────────────────
# 메시지 패싱 층
# ────────────────────────────────────────────────────────────────────────────

class DistanceGATLayer(nn.Module):
    """엣지 피처를 attention 에 반영하는 multi-head GAT 층(GATv2 방식).

    거리(RBF)가 attention 점수에 직접 들어갑니다. 가까운 접촉에 더 집중하라는 뜻이고,
    이게 "distance-aware" 의 내용입니다.
    """

    def __init__(self, dim, edge_dim, heads=4, dropout=0.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f'hidden_dim({dim}) 이 num_heads({heads}) 로 나누어떨어져야 합니다.')
        self.heads, self.head_dim = heads, dim // heads
        self.lin_src = nn.Linear(dim, dim)
        self.lin_dst = nn.Linear(dim, dim)
        self.lin_edge = nn.Linear(edge_dim, dim)
        self.att = nn.Parameter(torch.empty(1, heads, self.head_dim))
        nn.init.xavier_uniform_(self.att)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        n = h.shape[0]
        msg = (self.lin_src(h)[src] + self.lin_dst(h)[dst] + self.lin_edge(edge_attr))
        msg = msg.view(-1, self.heads, self.head_dim)
        logits = (torch.nn.functional.leaky_relu(msg, 0.2) * self.att).sum(dim=-1)

        # 목적지 노드별 softmax. 수치 안정을 위해 최대값을 빼고 지수화합니다.
        peak = scatter_sum(torch.zeros_like(logits), dst, n)
        peak = peak.index_reduce_(0, dst, logits, 'amax', include_self=False)
        weights = torch.exp(logits - peak[dst])
        denom = scatter_sum(weights, dst, n)[dst] + 1e-16
        alpha = self.dropout(weights / denom)

        aggregated = scatter_sum(msg * alpha.unsqueeze(-1), dst, n).reshape(n, -1)
        return self.norm(h + self.out(aggregated))


class EGNNLayer(nn.Module):
    """E(n)-equivariant 층. 좌표를 직접 갱신합니다.

    GAT 이 거리를 **스칼라 피처**로 쓰는 데 비해, EGNN 은 좌표 **벡터**를 층마다
    움직입니다. 원자가 서로 밀고 당기는 모습을 직접 모델링하므로 입체 충돌 판별에
    유리할 것으로 기대합니다.
    """

    def __init__(self, dim, edge_dim, dropout=0.0, update_coords=True,
                 normalize_coord_diff=True):
        super().__init__()
        self.update_coords = update_coords
        self.normalize = normalize_coord_diff
        self.edge_mlp = mlp([dim * 2 + edge_dim + 1, dim, dim], dropout, final_activation=True)
        self.node_mlp = mlp([dim * 2, dim, dim], dropout)
        self.coord_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.coord_mlp[-1].weight)       # 처음엔 좌표를 건드리지 않게
        nn.init.zeros_(self.coord_mlp[-1].bias)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, pos, edge_index, edge_attr, movable=None):
        src, dst = edge_index
        n = h.shape[0]
        diff = pos[src] - pos[dst]
        sq = (diff ** 2).sum(dim=-1, keepdim=True)
        m = self.edge_mlp(torch.cat([h[src], h[dst], edge_attr, sq], dim=-1))
        h = self.norm(h + self.node_mlp(torch.cat([h, scatter_sum(m, dst, n)], dim=-1)))
        if self.update_coords:
            scale = self.coord_mlp(m)
            if self.normalize:
                scale = scale / (sq.sqrt() + 1.0)        # 거리로 나눠 발산을 막습니다
            shift = scatter_sum(diff * scale, dst, n)
            if movable is not None:
                shift = shift * movable.unsqueeze(-1)
            pos = pos + shift
        return h, pos


# ────────────────────────────────────────────────────────────────────────────
# 전체 모델
# ────────────────────────────────────────────────────────────────────────────

class PoseScorer(nn.Module):
    """포즈 하나에 스칼라 점수를 매깁니다. 높을수록 정답에 가깝다는 뜻입니다."""

    def __init__(self, node_dim, edge_dim, global_dim, model_type='distance_gat',
                 hidden_dim=128, num_layers=4, num_heads=4, dropout=0.15,
                 use_global_features=True, readout='inter_edge_sum',
                 update_coords=True, normalize_coord_diff=True):
        super().__init__()
        self.model_type = model_type
        self.readout = readout
        self.use_global_features = bool(use_global_features)
        self.embed = mlp([node_dim, hidden_dim, hidden_dim], dropout, final_activation=True)

        if model_type == 'distance_gat':
            self.layers = nn.ModuleList([
                DistanceGATLayer(hidden_dim, edge_dim, num_heads, dropout)
                for _ in range(num_layers)])
        elif model_type == 'egnn':
            self.layers = nn.ModuleList([
                EGNNLayer(hidden_dim, edge_dim, dropout, update_coords, normalize_coord_diff)
                for _ in range(num_layers)])
        else:
            raise ValueError(f'모르는 model_type 입니다: {model_type}')

        # 상호작용 엣지 하나를 벡터로 만드는 함수.
        self.edge_readout = mlp([hidden_dim * 2 + edge_dim, hidden_dim, hidden_dim],
                                dropout, final_activation=True)
        # [중요] 합(sum) pooling 은 엣지 수에 비례해 크기가 커집니다. 정규화 없이
        # global feature 와 concat 하면 크기가 100배 큰 그래프 쪽이 head 를 지배하고,
        # 모델이 사실상 "접촉이 가장 많은 포즈"만 고르게 됩니다(실제로 관찰됐습니다 —
        # 다섯 epoch 동안 Top-1 포즈가 소수점 셋째 자리까지 똑같았습니다).
        # 그래서 pooling 결과를 LayerNorm 으로 눌러 두 가지를 같은 눈금에 올립니다.
        self.pool_norm = nn.LayerNorm(hidden_dim)
        # 다만 "접촉이 많다"는 것 자체는 쓸모 있는 신호이므로, 크기를 날리는 대신
        # 개수를 로그로 눌러 별도 스칼라로 따로 넣습니다.
        self.size_dim = 2
        head_in = hidden_dim + self.size_dim
        if self.use_global_features and global_dim > 0:
            self.global_encoder = mlp([global_dim, hidden_dim, hidden_dim], dropout,
                                      final_activation=True)
            self.global_norm = nn.LayerNorm(hidden_dim)
            head_in += hidden_dim
        else:
            self.global_encoder = None
            self.global_norm = None
        self.head = mlp([head_in, hidden_dim, hidden_dim // 2, 1], dropout)

    def forward(self, batch):
        h = self.embed(batch['x'])
        pos = batch['pos']
        edge_index, edge_attr = batch['edge_index'], batch['edge_attr']

        if self.model_type == 'egnn':
            # 단백질 포켓은 고정하고 리간드만 움직입니다. 우리가 점수를 매기는 대상이
            # 리간드 배치이고, 수용체까지 흔들면 무엇이 평가된 건지 흐려집니다.
            movable = batch['is_ligand'].to(pos.dtype)
            for layer in self.layers:
                h, pos = layer(h, pos, edge_index, edge_attr, movable)
        else:
            for layer in self.layers:
                h = layer(h, edge_index, edge_attr)

        pooled = self.pool_norm(self._readout(h, batch))
        pose_vector = torch.cat([pooled, self._size_features(batch)], dim=-1)
        if self.global_encoder is not None:
            pose_vector = torch.cat(
                [pose_vector, self.global_norm(self.global_encoder(batch['global']))], dim=-1)
        return self.head(pose_vector).squeeze(-1)

    def _size_features(self, batch):
        """포즈마다 상호작용 엣지 수와 노드 수를 로그로 눌러 넣습니다.

        pooling 을 LayerNorm 으로 정규화하면 "접촉이 몇 개인가"가 사라집니다. 그건
        버리기 아까운 신호라 크기를 통제한 형태로 따로 돌려줍니다.
        """
        num_poses = int(batch['num_poses'])
        src = batch['edge_index'][0]
        inter = batch['is_inter']
        device, dtype = batch['x'].device, batch['x'].dtype
        edge_count = scatter_sum(
            inter.to(dtype), batch['pose_batch'][src], num_poses) if inter.numel() else \
            torch.zeros(num_poses, device=device, dtype=dtype)
        node_count = scatter_sum(torch.ones_like(batch['pose_batch'], dtype=dtype),
                                 batch['pose_batch'], num_poses)
        return torch.stack([torch.log1p(edge_count), torch.log1p(node_count)], dim=-1)

    def _readout(self, h, batch):
        """상호작용 엣지만 모아 포즈 벡터를 만듭니다."""
        src, dst = batch['edge_index']
        num_poses = int(batch['num_poses'])
        if self.readout == 'inter_edge_sum':
            mask = batch['is_inter']
            if mask.any():
                e = self.edge_readout(torch.cat(
                    [h[src[mask]], h[dst[mask]], batch['edge_attr'][mask]], dim=-1))
                return scatter_sum(e, batch['pose_batch'][src[mask]], num_poses)
            return torch.zeros(num_poses, h.shape[1], dtype=h.dtype, device=h.device)
        if self.readout == 'node_sum':
            return scatter_sum(h, batch['pose_batch'], num_poses)
        if self.readout == 'ligand_sum':
            lig = batch['is_ligand']
            return scatter_sum(h[lig], batch['pose_batch'][lig], num_poses)
        raise ValueError(f'모르는 readout 입니다: {self.readout}')


def build_model(model_config, node_dim, edge_dim, global_dim):
    """설정의 `model:` 섹션으로 모델을 만듭니다."""
    cfg = dict(model_config or {})
    return PoseScorer(
        node_dim=node_dim, edge_dim=edge_dim, global_dim=global_dim,
        model_type=cfg.get('model_type', 'distance_gat'),
        hidden_dim=int(cfg.get('hidden_dim', 128)),
        num_layers=int(cfg.get('num_layers', 4)),
        num_heads=int(cfg.get('num_heads', 4)),
        dropout=float(cfg.get('dropout', 0.15)),
        use_global_features=bool(cfg.get('use_global_features', True)),
        readout=cfg.get('readout', 'inter_edge_sum'),
        update_coords=bool(cfg.get('update_coords', True)),
        normalize_coord_diff=bool(cfg.get('normalize_coord_diff', True)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
