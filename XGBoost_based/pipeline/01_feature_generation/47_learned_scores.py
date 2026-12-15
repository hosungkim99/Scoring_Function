#!/usr/bin/env python3
"""학습된 pose 평가 점수(47). GenScore(RTMScore 후속)를 zero-shot 으로 돌려 pose 마다 점수를 뽑고,
co-folding 모델이 스스로 매긴 신뢰도(ipTM·pLDDT 류)를 결과 JSON 에서 읽어 새 feature 묶음으로 더합니다.

**왜** (2026-11-13)

    팀 제안: "사람이 feature 를 고르지 말고 모델이 구조에서 직접 배운 점수를 써 보라."
    처음부터 GNN 을 학습하기 전에, 이미 학습된 pose 평가 모델을 그대로 돌려 **affinity 자리에서 비교**
    합니다. 질문은 "학습된 점수가 affinity(gnina 경험식)를 대신할 수 있는가" 입니다.
      [f] vs [affinity]                         단독으로 affinity 를 넘나
      [affinity, f] vs [affinity]               affinity 위에 보태나 (45 단독 기준)
      [f, cons_nn1_total] vs [affinity, cons_nn1_total]   현재 최선 집합에서 affinity 를 대신하나
    평가는 전부 45 에서 dev OOF 로 합니다. 이 파일은 점수만 뽑습니다. **GT·라벨을 읽지 않습니다.**

**GenScore 를 고른 이유**
    공개 가중치 · 포켓 PDB + 리간드 좌표만 입력 · 도킹 없이 채점 · MIT. RTMScore 의 일반화판이고
    GT_0.0 가중치가 RTMScore 에 해당합니다(같은 저자, 같은 틀). 점수는 "5Å 안 잔기-원자 쌍의
    거리 확률 합" 이라 **높을수록 좋은 pose** 입니다(run_an_eval_epoch 의 pred 경로).
    여러 가중치(GT_0.0_1 · GT_1.0_1 · GT_ft_1.0_1)를 같은 그래프에 얹어 열을 여러 개 냅니다.

**pose 마다 수용체가 다릅니다.** co-folding pose 는 단백질도 함께 예측되므로 포켓 PDB 를 pose 마다
    씁니다(46 과 같음). GenScore 의 VSDataset 은 단백질 하나에 리간드 여럿이지만, PDBbindDataset 은
    (단백질 그래프, 리간드 그래프) 쌍을 받으므로 그 경로로 시스템당 100 쌍을 한 번에 채점합니다.
    포켓은 리간드 중원자에서 --pocket-cutoff(기본 10Å, GenScore 학습 설정) 안 잔기, **고분자 잔기만**
    (물·금속·보조인자 제외 — GenScore 의 잔기 그래프는 아미노산을 전제로 합니다).

**학습 데이터 누출.** GenScore 는 PDBbind 로 학습했고 우리 시스템은 PDB 항목이라 겹칠 수 있습니다.
    --pdbbind-index 로 PDBbind 색인 파일을 주면 병합 때 겹치는 시스템을 overlap.csv 로 남깁니다.
    45 에서 겹침/비겹침을 나눠 보기 위한 것입니다. gnina CNN 점수에도 같은 문제가 있습니다.

**신뢰도.** pose 의 input_path 가 있는 샘플 폴더의 작은 JSON(기본 2 MiB 미만)을 읽어 숫자 스칼라를
    전부 conf_raw_<생성기>_<키> 로 남기고, 생성기마다 이름이 다른 공통 뜻 다섯을 conf_* 로 맞춥니다.
    생성기마다 척도가 달라 44 에서 "생성기 안 백분위" 변환 열도 같이 두는 것을 전제로 합니다.

실행
    --shard-index K --num-shards N      시스템을 N 등분해 K 번째 계산. 샤드·시스템 체크포인트로 재개
    --merge                             샤드를 합쳐 learned_features.parquet 와 보고서
    GenScore 저장소(git clone)는 --genscore-dir (기본 <프로젝트>/envs/GenScore). 환경은 47_setup_genscore_env.sh.

출력: out/learned/47_run_learned[_TAG]/
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import csv
import importlib.util
import json
import os
from pathlib import Path
import re
import time

# 46 을 모듈로 불러 같은 입력 처리(41·42 지원, 포켓 PDB, 제한 시간 실행기)를 재사용합니다.
# 등록표를 못 찾으면 같은 폴더에 있다고 보고 찾습니다(단독 사본에서도 돌게 하는 대비책).
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is not None:
    _paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
    _paths = importlib.util.module_from_spec(_paths_spec)
    _paths_spec.loader.exec_module(_paths)
    _c46_path = _paths.locate('46_toolcheck.py')
else:
    _c46_path = Path(__file__).resolve().with_name('46_toolcheck.py')
    if not _c46_path.is_file():
        raise RuntimeError('common/paths.py 도, 같은 폴더의 46_toolcheck.py 도 없습니다.')
_spec46 = importlib.util.spec_from_file_location('toolcheck_support', _c46_path)
c46 = importlib.util.module_from_spec(_spec46)
_spec46.loader.exec_module(c46)
c41, c42 = c46.c41, c46.c42
full, mp, roles, audit, helper = c46.full, c46.mp, c46.roles, c46.audit, c46.helper

VERSION = 'learned_0.1.3'
OUT_KIND = 'learned'
OUT_BASE = '47_run_learned'
BASE = c41.BASE
DEFAULT_INDEX = c41.DEFAULT_INDEX
DEFAULT_ROLES = c41.DEFAULT_ROLES
DEFAULT_GENSCORE_DIR = BASE.parent / 'envs' / 'GenScore'
KEYS = c41.KEYS

# ── GenScore 가중치 → 열 이름 ─────────────────────────────────────────────────
DEFAULT_MODELS = 'GT_0.0_1,GT_1.0_1,GT_ft_1.0_1'
# GenScore 예제(genscore.py main)의 모델 인자. 가중치 파일과 맞아야 하므로 바꾸지 않습니다.
GS_KWARGS = {'num_node_featsp': 41, 'num_node_featsl': 41, 'num_edge_featsp': 5, 'num_edge_featsl': 10,
             'hidden_dim0': 128, 'hidden_dim': 128, 'n_gaussians': 10, 'dropout_rate': 0.15,
             'dist_threhold': 5.0}


def model_column(variant):
    """GT_0.0_1 -> ls_gs_gt_0_0_1"""
    return 'ls_gs_' + re.sub(r'[^0-9a-zA-Z]+', '_', variant).strip('_').lower()


def encoder_of(variant):
    return 'gatedgcn' if variant.lower().startswith('gatedgcn') else 'gt'


# ── 신뢰도 공통 열: 생성기마다 이름이 다른 것을 뜻으로 맞춤(앞에서부터 처음 있는 키) ──
CONF_COMMON = {
    'conf_iptm': ('iptm', 'complex_iptm', 'interface_ptm'),
    'conf_ptm': ('ptm', 'complex_ptm'),
    'conf_rank': ('ranking_score', 'confidence_score', 'ranking_confidence', 'aggregate_score'),
    'conf_plddt': ('plddt', 'complex_plddt', 'mean_plddt', 'avg_plddt'),
    'conf_gpde': ('gpde', 'complex_pde', 'pde'),
}
# 리간드 체인 값 — summary.json 의 chain_iptm / chain_ptm / chain_pair_iptm(dict) 에서 리간드 체인 이름으로 꺼냅니다.
# 네 생성기(af3·pt2·of3·bt2)의 결과가 같은 writer 로 통일돼 있어 키가 같습니다(2026-11-13 확인).
CONF_LIGAND = ('conf_lig_iptm', 'conf_lig_ptm', 'conf_lig_pair_iptm')
CONF_FEATURES = tuple(CONF_COMMON) + CONF_LIGAND
CONF_MAX_JSON_BYTES = 2 * 1024 ** 2   # AF3 의 전체 confidences.json(PAE 행렬)은 읽지 않음


def ls_features(models):
    return tuple(model_column(m) for m in models)


def specification(models):
    return {
        'version': VERSION,
        'genscore': {'repository': 'https://github.com/sc8668/GenScore (MIT)', 'models': list(models),
                     'columns': list(ls_features(models)),
                     'score': '5Å 안 잔기-원자 쌍 거리 확률의 합(run_an_eval_epoch pred). 높을수록 좋은 pose',
                     'pocket': '리간드 중원자에서 --pocket-cutoff Å 안의 고분자 잔기만(물·금속·보조인자 제외)',
                     'ligand': '06 매핑 좌표를 얹은 중원자 템플릿(explicit_H=False, use_chirality=True)',
                     'dataset': 'PDBbindDataset — pose 마다 (포켓 그래프, 리간드 그래프) 쌍'},
        'confidence': {'columns': list(CONF_FEATURES), 'mapping': {k: list(v) for k, v in CONF_COMMON.items()},
                       'ligand_chain': 'conf_lig_iptm = chain_iptm[리간드 체인], conf_lig_ptm = chain_ptm[리간드 체인], '
                                       'conf_lig_pair_iptm = chain_pair_iptm 에서 리간드 체인이 낀 쌍의 평균',
                       'raw': 'conf_raw_<생성기>_<키>: 샘플 폴더의 2 MiB 미만 JSON 숫자 스칼라 전부',
                       'note': '생성기마다 척도가 다름. 44 에서 생성기 안 백분위 변환 열을 함께 둘 것'},
        'leakage': 'GenScore 는 PDBbind 로 학습. --pdbbind-index 를 주면 overlap.csv 에 겹치는 시스템 기록',
        'labels_used': False,
    }


# ── 포켓 PDB (46 의 함수와 같되 고분자 잔기만) ───────────────────────────────
def write_pocket_pdb(cif_path, ligand_chain, ligand_comp, out_path, ligand_xyz, cutoff):
    """리간드 잔기를 빼고, 리간드 중원자에서 cutoff Å 안에 원자가 있는 **고분자** 잔기만 PDB 로 씁니다.

    GenScore 의 단백질 그래프는 아미노산 잔기 단위라 물·이온·보조인자는 넣지 않습니다.
    돌려주는 값은 (남긴 잔기 수, 남긴 원자 수).
    """
    import gemmi
    import numpy as np
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    lig = np.asarray(ligand_xyz, dtype=np.float64)
    r2 = float(cutoff) ** 2
    n_res, n_atoms = 0, 0
    for model in st:
        for chain in model:
            drop = []
            for i, res in enumerate(chain):
                if chain.name == ligand_chain and res.name == ligand_comp:
                    drop.append(i); continue
                if res.het_flag == 'H' or res.name == 'HOH':
                    drop.append(i); continue
                xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res], dtype=np.float64)
                if xyz.size == 0 or ((xyz[:, None, :] - lig[None, :, :]) ** 2).sum(axis=2).min() > r2:
                    drop.append(i); continue
                n_res += 1; n_atoms += len(xyz)
            for i in sorted(drop, reverse=True):
                del chain[i]
        break   # 첫 모델만
    st.write_pdb(str(out_path))
    return n_res, n_atoms


# ── GenScore 호출 ─────────────────────────────────────────────────────────────
def genscore_modules(gs_dir):
    """GenScore 저장소를 sys.path 에 넣고 필요한 심볼을 가져옵니다(자식 프로세스에서 호출)."""
    gs_dir = Path(gs_dir)
    if not (gs_dir / 'GenScore' / 'data' / 'data.py').is_file():
        raise FileNotFoundError(f'GenScore 저장소가 아닙니다: {gs_dir}')
    if str(gs_dir) not in sys.path:
        sys.path.insert(0, str(gs_dir))
    import torch as th
    from torch_geometric.loader import DataLoader
    from GenScore.data.data import PDBbindDataset
    from GenScore.feats.mol2graph_rdmda_res import prot_to_graph, mol_to_graph, load_mol
    from GenScore.model.utils import run_an_eval_epoch
    from GenScore.model.model import GenScore, GraphTransformer, GatedGCN
    return {'th': th, 'DataLoader': DataLoader, 'PDBbindDataset': PDBbindDataset,
            'prot_to_graph': prot_to_graph, 'mol_to_graph': mol_to_graph, 'load_mol': load_mol,
            'run_an_eval_epoch': run_an_eval_epoch, 'GenScore': GenScore,
            'GraphTransformer': GraphTransformer, 'GatedGCN': GatedGCN}


def build_model(gs, weights_path, encoder, device):
    """genscore.py scoring() 의 모델 구성을 그대로 따릅니다."""
    th = gs['th']
    k = GS_KWARGS
    if encoder == 'gt':
        mk = lambda n_in, n_edge: gs['GraphTransformer'](
            in_channels=n_in, edge_features=n_edge, num_hidden_channels=k['hidden_dim0'],
            activ_fn=th.nn.SiLU(), transformer_residual=True, num_attention_heads=4,
            norm_to_apply='batch', dropout_rate=0.15, num_layers=6)
    else:
        mk = lambda n_in, n_edge: gs['GatedGCN'](
            in_channels=n_in, edge_features=n_edge, num_hidden_channels=k['hidden_dim0'],
            residual=True, dropout_rate=0.15, equivstable_pe=False, num_layers=6)
    ligmodel = mk(k['num_node_featsl'], k['num_edge_featsl'])
    protmodel = mk(k['num_node_featsp'], k['num_edge_featsp'])
    model = gs['GenScore'](ligmodel, protmodel, in_channels=k['hidden_dim0'], hidden_dim=k['hidden_dim'],
                           n_gaussians=k['n_gaussians'], dropout_rate=k['dropout_rate'],
                           dist_threhold=k['dist_threhold']).to(device)
    try:
        ckpt = th.load(str(weights_path), map_location=th.device(device), weights_only=False)
    except TypeError:   # weights_only 인자가 없는 옛 torch
        ckpt = th.load(str(weights_path), map_location=th.device(device))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def load_pocket(pdb_path):
    """포켓 PDB -> RDKit Mol. GenScore 의 load_mol(.pdb) 과 같되, sanitize 가 실패하는 포켓도 살립니다.

    예측 구조에는 원자가 가까워 RDKit 근접 결합이 원자가 한도를 넘는 잔기가 가끔 있습니다
    ("Explicit valence for atom # 59 O, 3"). GenScore 의 load_mol 은 그때 None 을 받아
    AssignStereochemistryFrom3D 에서 ArgumentError 로 죽습니다(표본에서 5/200 pose). 여기서는
    sanitize 없이 다시 읽고 가능한 부분만 정리합니다. 잔기 그래프는 원자 이름·좌표·잔기 정보만 쓰므로
    결합 정리가 덜 돼도 feature 는 같습니다.
    """
    from rdkit import Chem
    mol = Chem.MolFromPDBFile(str(pdb_path), removeHs=True)
    if mol is None:
        mol = Chem.MolFromPDBFile(str(pdb_path), removeHs=True, sanitize=False)
        if mol is None:
            raise ValueError('pocket_pdb_unreadable')
        mol.UpdatePropertyCache(strict=False)
        try:
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES)
        except Exception:
            pass
    try:
        Chem.AssignStereochemistryFrom3D(mol)
    except Exception:
        pass
    return mol


def score_pairs(pairs, gs_dir, models, cutoff, batch_size, device, threads):
    """pairs = [(pose_id, 포켓 PDB 경로, 리간드 RDKit Mol)]. 돌려주는 값:
    ({pose_id: {열: 점수}}, {pose_id: 오류}, {'graph_s':…, 'infer_s':…}).
    자식 프로세스에서 한 번에 돕니다(모델 로드 포함). 그래프를 한 번 만들고 가중치마다 추론만 반복합니다.
    """
    gs = genscore_modules(gs_dir)
    th = gs['th']
    th.set_num_threads(max(1, int(threads)))
    t0 = time.perf_counter()
    ids, gps, gls, errors = [], [], [], {}
    for pose_id, pdb, lig in pairs:
        try:
            pocket = load_pocket(pdb)
            gp = gs['prot_to_graph'](pocket, cutoff)
            # GenScore 는 리간드 SDF 를 읽은 뒤 3D 에서 입체 표지를 다시 매깁니다. 같은 절차를 따릅니다.
            from rdkit import Chem
            Chem.AssignStereochemistryFrom3D(lig)
            gl = gs['mol_to_graph'](lig, explicit_H=False, use_chirality=True)
            if gp is None or gl is None:
                raise ValueError('graph_none')
        except Exception as exc:
            errors[pose_id] = f'graph: {type(exc).__name__}: {exc}'[:200]
            continue
        ids.append(pose_id); gps.append(gp); gls.append(gl)
    graph_s = time.perf_counter() - t0
    scores = {pid: {} for pid in ids}
    infer_s = 0.0
    if ids:
        ds = gs['PDBbindDataset'](ids=list(ids), ligs=gls, prots=gps)
        loader = gs['DataLoader'](dataset=ds, batch_size=batch_size, shuffle=False, num_workers=0)
        for variant, weights in models:
            t1 = time.perf_counter()
            col = model_column(variant)
            try:
                model = build_model(gs, weights, encoder_of(variant), device)
                preds = gs['run_an_eval_epoch'](model, loader, pred=True,
                                                dist_threhold=GS_KWARGS['dist_threhold'], device=device)
                preds = [float(x) for x in preds]
                if len(preds) != len(ids):
                    raise ValueError(f'pred_count {len(preds)} != {len(ids)}')
                for pid, v in zip(ids, preds):
                    scores[pid][col] = v
            except Exception as exc:
                msg = f'{variant}: {type(exc).__name__}: {exc}'[:200]
                for pid in ids:
                    errors[pid] = (errors.get(pid, '') + ' | ' + msg).strip(' |')
            infer_s += time.perf_counter() - t1
    return scores, errors, {'graph_s': graph_s, 'infer_s': infer_s}


# ── co-folding 신뢰도 ────────────────────────────────────────────────────────
def _flatten_numbers(obj, prefix, out, depth=0):
    """dict 의 숫자 스칼라(그리고 한 단계 아래 dict 의 스칼라)만 모읍니다. 리스트·행렬은 건너뜁니다."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f'{prefix}_{k}' if prefix else str(k)
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                out[key] = float(v)
            elif isinstance(v, dict) and depth < 1:
                _flatten_numbers(v, key, out, depth + 1)


def read_confidence(sample_dir, max_bytes=CONF_MAX_JSON_BYTES):
    """샘플 폴더의 작은 JSON 들을 읽어 최상위 키를 합친 dict 로(summary.json + meta.json). 없으면 빈 dict."""
    raw = {}
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        return raw
    for p in sorted(sample_dir.glob('*.json')):
        try:
            if p.stat().st_size > max_bytes:
                continue
            with p.open(encoding='utf-8') as fh:
                obj = json.load(fh)
        except Exception:
            continue
        if isinstance(obj, dict):
            for k, v in obj.items():
                raw.setdefault(k, v)
    return raw


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def confidence_columns(gen, raw, ligand_chain=None):
    """공통 열 conf_*, 리간드 체인 열 conf_lig_*, 원본 열 conf_raw_<gen>_<키>."""
    cols = {}
    found = {}
    _flatten_numbers(raw, '', found)
    lower = {k.lower(): v for k, v in found.items()}
    for col, cands in CONF_COMMON.items():
        for c in cands:
            if c in lower:
                cols[col] = lower[c]; break
    if ligand_chain is not None:
        ci, cp, cpi = raw.get('chain_iptm'), raw.get('chain_ptm'), raw.get('chain_pair_iptm')
        if isinstance(ci, dict) and _num(ci.get(ligand_chain)) is not None:
            cols['conf_lig_iptm'] = _num(ci[ligand_chain])
        if isinstance(cp, dict) and _num(cp.get(ligand_chain)) is not None:
            cols['conf_lig_ptm'] = _num(cp[ligand_chain])
        if isinstance(cpi, dict):
            vals = []
            for a, row in cpi.items():
                if a == ligand_chain or not isinstance(row, dict):
                    continue
                v = _num(row.get(ligand_chain))
                if v is not None:
                    vals.append(v)
            row_l = cpi.get(ligand_chain)
            if isinstance(row_l, dict):
                vals.extend(v for b, v0 in row_l.items() if b != ligand_chain for v in [_num(v0)] if v is not None)
            if vals:
                cols['conf_lig_pair_iptm'] = sum(vals) / len(vals)
    safe_gen = re.sub(r'[^0-9a-zA-Z]+', '_', str(gen)).strip('_').lower()
    for k, v in found.items():
        cols[f'conf_raw_{safe_gen}_' + re.sub(r'[^0-9a-zA-Z]+', '_', k).strip('_').lower()] = v
    return cols


# ── 시스템 처리 ───────────────────────────────────────────────────────────────
def process_system(system, poses, entities, ligand_entity, max_bytes, work, args, timing, models):
    poses = sorted(poses, key=lambda p: (p['model'], int(p['seed']), int(p['sample'])))
    if args.poses_per_system:
        step = max(1, len(poses) // args.poses_per_system)
        poses = poses[::step][:args.poses_per_system]
    rows = []
    smiles = ((ligand_entity or {}).get('canonical_smiles') or (ligand_entity or {}).get('smiles'))
    if not smiles or (isinstance(entities, tuple) and entities and entities[0] == 'error'):
        return rows
    template, _ = mp.template_from_smiles(smiles)
    n_t = template.GetNumAtoms()
    cache, system_skip = {}, None
    pairs, by_id = [], {}
    for p in poses:
        row = {k: p[k] for k in KEYS}
        row['pose_id'] = c41.pose_id_of(p)
        by_id[row['pose_id']] = row
        if system_skip:
            row['status'] = 'skipped'; rows.append(row); continue
        t0 = time.perf_counter()
        try:
            atoms = c41.read_atom_rows(p['input_path'], p.get('file_size_bytes'),
                                       p.get('file_mtime_ns'), max_bytes)
            gen = p['model']
            coords = None
            if gen in cache:
                chain, comp, name_to_t, _rch = cache[gen]
                coords = c41.ligand_coords_by_name(atoms, chain, comp, name_to_t, n_t)
            if coords is None:
                rec_rows, lig_rows, mapping_entry, reasons, _ = full.map_pose(
                    p['input_path'], p.get('file_size_bytes'), p.get('file_mtime_ns'),
                    entities, ligand_entity, max_bytes)
                if reasons:
                    row['status'] = 'skipped'
                    if set(reasons) & c41.SYSTEM_LEVEL_SKIP:
                        system_skip = list(reasons)
                    rows.append(row); continue
                if not mapping_entry.get('atom_mapping') or len(mapping_entry['atom_mapping']) != n_t:
                    row['status'] = 'skipped'; rows.append(row); continue
                chain, comp, name_to_t = c41.ligand_template_from_mapping(atoms, mapping_entry)
                rchains = c41.receptor_chains_from_rows(atoms, rec_rows)
                cache.setdefault(gen, (chain, comp, name_to_t, rchains))
                coords = c41.ligand_coords_from_mapping(atoms, mapping_entry, n_t)
            chain, comp, _, _ = cache[gen]
            if not args.no_confidence:
                conf = read_confidence(Path(p['input_path']).parent)
                row.update(confidence_columns(p['model'], conf, ligand_chain=chain))
                row['conf_n_keys'] = len(conf)
                row['ligand_chain'] = chain
            pdb = work / f"{row['pose_id'].replace('|', '_')}.pdb"
            n_res, n_atoms = write_pocket_pdb(p['input_path'], chain, comp, pdb, coords, args.pocket_cutoff)
            row['pocket_residues'] = n_res
            row['pocket_atoms'] = n_atoms
            if n_res == 0:
                row['status'] = 'error'; row['error_message'] = 'empty_pocket'; rows.append(row); continue
            lig = c42.with_conformer(template, coords)
            pairs.append((row['pose_id'], pdb, lig))
            row['status'] = 'pending'
        except Exception as exc:
            row['status'] = 'error'; row['error_message'] = f'{type(exc).__name__}: {exc}'[:300]
        finally:
            timing['prep_s'] += time.perf_counter() - t0
        rows.append(row)
    # 시스템의 pose 전부를 자식 프로세스에서 한 번에 채점. 제한 시간을 넘기면 시스템 전체가 timeout.
    if pairs:
        t1 = time.perf_counter()
        status, payload = c46.call_with_limit(score_pairs, args.system_timeout, pairs, str(args.genscore_dir),
                                              models, args.pocket_cutoff, args.batch_size, args.device,
                                              args.threads)
        timing['score_s'] += time.perf_counter() - t1
        if status == 'ok':
            scores, errors, t = payload
            timing['graph_s'] += t['graph_s']; timing['infer_s'] += t['infer_s']
            for pid, _pdb, _lig in pairs:
                row = by_id[pid]
                sc = scores.get(pid, {})
                row.update(sc)
                if pid in errors:
                    row['ls_error'] = errors[pid]
                row['ls_ok'] = bool(sc) and len(sc) == len(models)
                row['status'] = 'computed' if sc else 'error'
                if not sc and 'error_message' not in row:
                    row['error_message'] = errors.get(pid, 'no_score')
        else:
            msg = f'timeout>{args.system_timeout:g}s' if status == 'timeout' else str(payload)
            timing['system_timeouts' if status == 'timeout' else 'system_errors'] += 1
            for pid, _pdb, _lig in pairs:
                row = by_id[pid]
                row['ls_ok'] = False; row['ls_error'] = msg
                row['status'] = 'error'; row['error_message'] = msg
            print(f'  {system}: 채점 실패 — {msg}', flush=True)
    if not args.keep_work:
        for pid, pdb, _lig in pairs:
            try:
                Path(pdb).unlink()
            except OSError:
                pass
    return rows


def resolve_models(args):
    """'GT_0.0_1,GT_1.0_1' -> [(variant, 가중치 경로)]. 파일이 없거나 LFS 포인터(아주 작음)면 멈춥니다."""
    out = []
    for v in [x.strip() for x in str(args.models).split(',') if x.strip()]:
        w = Path(args.genscore_dir) / 'trained_models' / f'{v}.pth'
        if not w.is_file():
            raise FileNotFoundError(f'가중치가 없습니다: {w}')
        if w.stat().st_size < 100 * 1024:
            raise RuntimeError(f'가중치 파일이 너무 작습니다({w.stat().st_size} B). git-lfs 포인터인지 확인: {w}')
        out.append((v, w))
    if not out:
        raise ValueError('--models 가 비었습니다.')
    return out


# ── 샤드 ─────────────────────────────────────────────────────────────────────
def run_shard(args):
    import pandas as pd
    out = c41.ensure_dir(BASE / OUT_KIND / (OUT_BASE + (f'_{args.tag}' if args.tag else '')))
    shards = c41.ensure_dir(out / 'shards')
    work = c41.ensure_dir(out / 'work' / f'shard_{args.shard_index:04d}')
    c41.ensure_dir(out / 'tmp'); c41.ensure_dir(out / 'cache')
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    shard_path = shards / f'shard_{args.shard_index:04d}.parquet'
    done_marker = shards / f'shard_{args.shard_index:04d}.done'
    if done_marker.exists() and shard_path.exists():
        print(f'SHARD {args.shard_index}: 이미 완료되어 건너뜁니다(resume).', flush=True)
        return 0
    if shard_path.exists() and not done_marker.exists():
        helper.checked_path(shard_path).unlink()
        print(f'SHARD {args.shard_index}: 불완전 파일 제거 후 재생성합니다.', flush=True)
    started = time.perf_counter()
    models = resolve_models(args)
    cols = ls_features([v for v, _ in models])
    try:
        genscore_modules(args.genscore_dir)   # 부모에서는 import 만 확인(torch 연산은 자식에서만)
    except Exception as exc:
        raise SystemExit(f'GenScore import 실패: {exc}')
    max_bytes = args.max_cif_mib * 1024 ** 2
    by_system = c41.load_index_systems(args.index_run)
    all_systems = c41.select_systems(sorted(by_system), args.max_systems)
    my_systems = [s for i, s in enumerate(all_systems) if i % args.num_shards == args.shard_index]
    print(f'전체 시스템 {len(by_system)}개 중 대상 {len(all_systems)}개'
          + (f' (--max-systems {args.max_systems} 표본)' if args.max_systems else ' (전체)'), flush=True)
    ligand_entity = {}
    with (args.roles_run / 'input_entities.csv').open(newline='', encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            if r.get('input_kind') == 'ligand':
                ligand_entity.setdefault(r['system_id'], r)
    print(f'SHARD {args.shard_index}/{args.num_shards}: 시스템 {len(my_systems)}개 '
          f'| 시스템당 pose {args.poses_per_system or "전부"} | 모델 {[v for v, _ in models]} '
          f'| 포켓 {args.pocket_cutoff}Å | 장치 {args.device}', flush=True)
    partial = c41.ensure_dir(shards / f'partial_{args.shard_index:04d}')
    rows, status_counter, timing = [], Counter(), Counter()
    resumed = 0
    for n_done, system in enumerate(my_systems, start=1):
        part_path = partial / f'{system}.parquet'
        sys_rows = None
        if part_path.exists():
            try:
                sys_rows = pd.read_parquet(part_path).to_dict('records')
                resumed += 1
            except Exception:
                helper.checked_path(part_path).unlink()
                print(f'SHARD {args.shard_index}: {system} 체크포인트가 깨져 다시 계산', flush=True)
        if sys_rows is None:
            t_sys = time.perf_counter()
            try:
                meta_src = by_system[system][0]
                meta = {'manifest_path': meta_src['manifest_path'], 'manifest_sha256': meta_src['manifest_sha256']}
                _r, ents, _d = roles.inspect_input(system, meta, max_bytes, 30)
            except Exception as exc:
                ents = ('error', f'{type(exc).__name__}: {exc}')
            raw = process_system(system, by_system[system], ents, ligand_entity.get(system),
                                 max_bytes, work, args, timing, models)
            sys_rows = []
            if not raw:
                for p_ in by_system[system]:
                    sys_rows.append({**{k: p_[k] for k in KEYS}, 'pose_id': c41.pose_id_of(p_),
                                     'status': 'skipped', 'error_message': 'no_smiles_or_role_error'})
            sys_rows.extend(raw)
            sys_frame = pd.DataFrame(sys_rows)
            for c in (*cols, *CONF_FEATURES):
                if c not in sys_frame.columns:
                    sys_frame[c] = None
            c41.write_parquet(part_path, sys_frame)
            n_res = next((r.get('pocket_residues') for r in sys_rows if r.get('pocket_residues')), None)
            n_ok = sum(1 for r in sys_rows if r.get('status') == 'computed')
            print(f'SHARD {args.shard_index}: {system} pose {len(sys_rows)} computed {n_ok} '
                  f'{time.perf_counter() - t_sys:.0f}s (포켓 잔기 {n_res})', flush=True)
        rows.extend(sys_rows)
        for r in sys_rows:
            status_counter[r.get('status') or 'unknown'] += 1
        if n_done % 2 == 0 or n_done == len(my_systems):
            el = time.perf_counter() - started
            print(f'SHARD {args.shard_index}: 시스템 {n_done}/{len(my_systems)} pose {len(rows)} '
                  f'({el:.0f}s, 준비 {timing["prep_s"]:.0f}s, 그래프 {timing["graph_s"]:.0f}s, '
                  f'추론 {timing["infer_s"]:.0f}s{f", 재개 {resumed}" if resumed else ""})', flush=True)
    frame = pd.DataFrame(rows)
    for c in (*cols, *CONF_FEATURES):
        if c not in frame.columns:
            frame[c] = None
    c41.write_parquet(shard_path, frame)
    helper.write_json(done_marker, {
        'shard_index': args.shard_index, 'num_shards': args.num_shards, 'systems': len(my_systems),
        'poses': len(rows), 'status_counts': dict(status_counter), 'timing': dict(timing),
        'resumed_systems': resumed, 'models': [v for v, _ in models], 'pocket_cutoff': args.pocket_cutoff,
        'system_timeout_s': args.system_timeout, 'elapsed_seconds': time.perf_counter() - started})
    print('SHARD STATUS:', 'OK' if status_counter.get('error', 0) == 0 else 'HAS_ERRORS', flush=True)
    print('SHARD POSES:', len(rows), '| COMPUTED:', status_counter.get('computed', 0),
          '| SKIPPED:', status_counter.get('skipped', 0), '| ERRORS:', status_counter.get('error', 0),
          flush=True)
    return 0


# ── 병합 ─────────────────────────────────────────────────────────────────────
def load_pdbbind_ids(path):
    """PDBbind 색인(INDEX_general_PL_data.*)에서 PDB ID 집합. '#' 줄은 주석, 첫 열이 ID."""
    ids = set()
    with Path(path).open(encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if not line.strip() or line.startswith('#'):
                continue
            ids.add(line.split()[0].strip().lower())
    return ids


def run_merge(args):
    import pandas as pd
    import pyarrow.parquet as pq
    out = c41.ensure_dir(BASE / OUT_KIND / (OUT_BASE + (f'_{args.tag}' if args.tag else '')))
    files = sorted((out / 'shards').glob('shard_*.parquet'))
    if not files:
        raise FileNotFoundError('병합할 샤드 parquet 이 없습니다.')
    started = time.perf_counter()
    merged = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if merged.duplicated(list(KEYS)).any():
        raise RuntimeError('샤드 병합에 pose 식별자 중복이 있습니다.')
    merged = merged.sort_values(list(KEYS), kind='mergesort').reset_index(drop=True)
    for c in ('status', 'ls_ok', 'ls_error', 'error_message'):
        if c not in merged.columns:
            merged[c] = None      # 오류가 0 이면 이 열들이 생기지 않습니다(sample2). 있어야 아래가 돕니다.
    models = [x.strip() for x in str(args.models).split(',') if x.strip()]
    cols = list(ls_features(models))
    feats = cols + list(CONF_FEATURES)
    for c in feats:
        merged[c] = pd.to_numeric(merged[c], errors='coerce') if c in merged else float('nan')
    idx_total = 0
    for batch in pq.ParquetFile(args.index_run / 'pose_index.parquet').iter_batches(
            batch_size=50000, columns=['status'], use_threads=False):
        idx_total += sum(1 for s_ in batch.column('status').to_pylist() if s_ == 'ok')
    status_counter = Counter(merged['status'].fillna('unknown'))
    computed = merged[merged['status'] == 'computed']
    variance, summary = {}, {}
    if len(computed):
        g = computed.groupby('system_id')
        for f in feats:
            nun = g[f].nunique(dropna=True)
            variance[f] = {'constant_share': round(float((nun <= 1).mean()), 4), 'systems': int(nun.size)}
            summary[f] = {'mean': (round(float(computed[f].mean()), 4) if computed[f].notna().any() else None),
                          'missing_share': round(float(computed[f].isna().mean()), 4)}
    # 생성기별 신뢰도 커버리지(어느 생성기에 어떤 키가 있었나)
    conf_cov = {}
    if 'model' in merged:
        for gen, sub in merged.groupby('model'):
            conf_cov[str(gen)] = {c: round(float(sub[c].notna().mean()), 4) for c in CONF_FEATURES}
    errors = Counter()
    for col in ('ls_error', 'error_message'):
        if col in merged:
            for v in merged[col].dropna():
                errors[f'{col}: {str(v)[:80]}'] += 1
    overlap = None
    if args.pdbbind_index and Path(args.pdbbind_index).is_file():
        ids = load_pdbbind_ids(args.pdbbind_index)
        systems = sorted(merged['system_id'].unique())
        rows_ov = [{'system_id': s, 'pdb_id': s.split('__')[0].lower(),
                    'in_pdbbind': s.split('__')[0].lower() in ids} for s in systems]
        audit.save_csv(out / 'overlap.csv', rows_ov, ('system_id', 'pdb_id', 'in_pdbbind'))
        overlap = {'pdbbind_ids': len(ids), 'systems': len(systems),
                   'overlapping_systems': sum(r['in_pdbbind'] for r in rows_ov),
                   'share': round(sum(r['in_pdbbind'] for r in rows_ov) / max(1, len(systems)), 4)}
    audit.save_csv(out / 'pose_status.csv',
                   merged[[*KEYS, 'pose_id', 'status', 'ls_ok', 'error_message']].to_dict('records'),
                   (*KEYS, 'pose_id', 'status', 'ls_ok', 'error_message'))
    helper.write_json(out / 'feature_spec.json', specification(models))
    report = {
        'version': VERSION, 'mode': 'merge', 'output_dir': str(out), 'shards_merged': len(files),
        'poses_merged': int(len(merged)), 'index_ok_poses': idx_total,
        'completeness_ok': bool(len(merged) == idx_total), 'status_counts': dict(status_counter),
        'systems_computed': int(computed['system_id'].nunique()) if len(computed) else 0,
        'features': feats, 'within_system_variance': variance, 'summary': summary,
        'confidence_coverage_by_generator': conf_cov, 'pdbbind_overlap': overlap,
        'top_errors': dict(errors.most_common(10)), 'elapsed_seconds': time.perf_counter() - started}
    helper.write_json(out / 'merge_report.json', report)
    c41.write_parquet(out / 'learned_features.parquet', merged)   # 보고서 뒤, 마지막에
    ok = report['completeness_ok'] or args.allow_partial
    helper.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': 'LEARNED_FEATURES_COMPLETE' if ok else 'INCOMPLETE',
        'output_dir': str(out), 'poses': int(len(merged)), 'index_ok_poses': idx_total,
        'computed': status_counter.get('computed', 0), 'features': feats})
    print('MERGE:', 'OK' if ok else 'INCOMPLETE', '| poses', len(merged), '/', idx_total,
          '| computed', status_counter.get('computed', 0), '| skipped', status_counter.get('skipped', 0),
          '| errors', status_counter.get('error', 0), flush=True)
    print('시스템 내 상수 비율 / 결측 비율 (feature 별):', flush=True)
    for f in feats:
        v, sm = variance.get(f), summary.get(f)
        if v:
            print(f"  {f:28s} const {v['constant_share']:.3f}  missing {sm['missing_share']:.3f}  mean {sm['mean']}",
                  flush=True)
    if conf_cov:
        print('생성기별 신뢰도 열 커버리지:', flush=True)
        for gen, d in conf_cov.items():
            print(f'  {gen:6s}', {k: v for k, v in d.items()}, flush=True)
    if overlap:
        print('PDBbind 겹침:', overlap, flush=True)
    if errors:
        print('오류 상위:', dict(errors.most_common(5)), flush=True)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description='학습된 pose 평가 점수(GenScore zero-shot) + co-folding 신뢰도 추출')
    parser.add_argument('--shard-index', type=int, default=None,
                        help='생략하면 SLURM_ARRAY_TASK_ID. --merge 가 아니면 필수')
    parser.add_argument('--num-shards', type=int, default=200)
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--allow-partial', action='store_true', help='병합: 일부 샤드만 있어도 완료로 침(표본용)')
    parser.add_argument('--index-run', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--roles-run', type=Path, default=DEFAULT_ROLES)
    parser.add_argument('--max-systems', type=int, default=None, help='표본 점검용. 생략하면 전체')
    parser.add_argument('--poses-per-system', type=int, default=None, help='생략하면 100개 전부')
    parser.add_argument('--genscore-dir', type=Path, default=DEFAULT_GENSCORE_DIR,
                        help='GenScore 저장소(git clone) 경로. trained_models/ 가 안에 있어야 함')
    parser.add_argument('--models', type=str, default=DEFAULT_MODELS,
                        help='쉼표로 나눈 가중치 이름(trained_models/<이름>.pth). GT_* 는 gt, GatedGCN_* 는 gatedgcn 인코더')
    parser.add_argument('--pocket-cutoff', type=float, default=10.0, help='포켓 잔기 선택 거리(Å). GenScore 학습 설정 10')
    parser.add_argument('--system-timeout', type=float, default=900.0,
                        help='시스템(최대 100 pose) 채점 제한(초). 넘기면 그 시스템은 error. 0 이면 제한 없음')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cpu', help="'cpu' 또는 'cuda'")
    parser.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '2')))
    parser.add_argument('--no-confidence', action='store_true', help='co-folding 신뢰도 JSON 을 읽지 않음')
    parser.add_argument('--pdbbind-index', type=Path, default=None,
                        help='병합: PDBbind 색인 파일(INDEX_general_PL_data.*). 주면 overlap.csv 작성')
    parser.add_argument('--keep-work', action='store_true')
    parser.add_argument('--max-cif-mib', type=int, default=128)
    parser.add_argument('--tag', type=str, default=None)
    args = parser.parse_args()
    if args.merge:
        return run_merge(args)
    if args.shard_index is None:
        env = os.environ.get('SLURM_ARRAY_TASK_ID')
        if env is None:
            raise SystemExit('--shard-index 또는 SLURM_ARRAY_TASK_ID 가 필요합니다.')
        args.shard_index = int(env)
    if not (0 <= args.shard_index < args.num_shards):
        raise SystemExit('--shard-index 는 0 이상 --num-shards 미만이어야 합니다.')
    return run_shard(args)


if __name__ == '__main__':
    raise SystemExit(main())
