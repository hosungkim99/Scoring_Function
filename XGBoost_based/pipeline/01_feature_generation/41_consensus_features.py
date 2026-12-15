#!/usr/bin/env python3
"""feature 추가 (a) — pose 끼리의 합의(consensus). 시스템 안 100개 pose 의 쌍별 거리.

**왜 이게 먼저인가** (38·39·40번, 2026-11-09~10)

    현재 63개 feature 는 전부 pose 를 **홀로** 봅니다. 같은 시스템의 다른 99개와
    비교하는 feature 가 0개입니다. 38번 진단은 "점수는 답을 20위 안에 올리는데
    5자리를 거의 같은 pose 로 채운다"였고, 40번 사다리는 "지금 feature 로는 어떤
    학습기도 affinity 단독을 못 넘는다"였습니다. 남은 정보원이 이것입니다.
    사전 근거: ConsDock(2002) 군집 population 으로 top-1 60%. 38번 선택 상한 31 타깃.

**무엇을 재나**

    시스템 하나의 pose 100개에 대해 100×100 리간드 중원자 RMSD 행렬을 만들고,
    그 행렬에서 pose 마다 8개 feature 를 냅니다. 행렬 자체도 저장합니다 —
    같은 행렬이 선택 규칙(2Å 하드 제약)에 그대로 쓰이기 때문입니다.

**거리의 정의 — 세 가지를 반드시 처리해야 합니다**

    1. 좌표계   co-folding 출력은 pose 마다 수용체 좌표계가 다릅니다. 그대로 재면
                리간드 거리가 아니라 수용체 회전을 잽니다. **쌍마다 수용체 CA 로
                Kabsch 정렬**한 뒤 리간드 거리를 잽니다(쌍별 정렬이라 기준 pose 의존 없음).
    2. 원자 순서  생성기마다 리간드 원자 이름·순서가 다릅니다(06번 파일럿 38/38 시스템).
                06번 원자 대응으로 **템플릿 SMILES 순서**로 맞춥니다.
    3. 대칭     리간드 84%가 대칭 다중도 2~72 입니다(06번 파일럿). 템플릿 그래프의
                자기동형을 열거해 **순열 중 최소 RMSD** 를 씁니다. 안 하면 같은 pose 를
                3~4Å 떨어진 다른 pose 로 셉니다.

**비용을 가르는 지렛대 — 매핑 재사용**

    06 매핑(부분구조 매칭)은 21번에서 샤드당 최대 1:44h 를 먹은 병목입니다.
    여기서는 **생성기당 첫 pose 만 매핑**하고, 같은 생성기의 나머지 24개는 리간드
    원자 **이름**이 같은지 확인한 뒤 이름으로 대응을 재사용합니다. 이름이 다르면
    그 pose 만 다시 매핑합니다. 재사용 여부를 pose 마다 기록합니다.

**feature 8개** (전부 pose 마다 다릅니다 — 병합 때 시스템 내 분산을 검사합니다)

    cons_nn2_total        나와 RMSD < 2Å 인 다른 pose 수 (0~99)
    cons_nn2_other_gen    그중 다른 생성기에서 온 것의 수
    cons_gen_agree_2A     나와 2Å 이내 pose 를 하나라도 가진 다른 생성기 수 (0~3)
    cons_nn1_total        RMSD < 1Å 인 다른 pose 수
    cons_nearest_dist     가장 가까운 다른 pose 까지의 RMSD
    cons_medoid_dist      100개의 메도이드까지의 RMSD
    cons_mean_dist        다른 99개까지의 평균 RMSD
    cons_cluster_rank_2A  그리디 2Å 군집 후 내 군집의 크기 순위 (1 = 가장 큼)

**진단 열** (feature 아님)

    cons_ca_rmsd_mean     정렬 후 수용체 CA RMSD 의 다른 99개 평균. 크면 수용체가
                          달라서 리간드 거리의 뜻이 약해집니다
    cons_n_atoms, cons_automorphisms, cons_automorphisms_truncated, cons_mapping_reused

**GT 를 쓰지 않습니다.** sc_rmsd·라벨을 읽지 않으며 test 를 열지 않습니다
(추출은 라벨과 무관하므로 4,603 시스템 전부 처리합니다).

샤드 인덱스는 SLURM_ARRAY_TASK_ID 또는 --shard-index 로 받습니다.
출력: out/consensus/41_run_consensus[_TAG]/ (shards/ 아래 샤드, 병합본은 같은 폴더)
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import time

PIPELINE_DIR = Path(__file__).resolve().parent.parent

# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('common/paths.py 를 찾지 못했습니다. pipeline/ 안에서 실행해야 합니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)


def _load(name):
    """pipeline/ 의 형제 모듈을 불러옵니다(코드를 복사하지 않습니다)."""
    p = _paths.locate(name)
    spec = importlib.util.spec_from_file_location(name.replace('.py', ''), p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


full = _load('20_combined_extractor_full.py')   # map_pose: 역할 대응 + 06 원자 대응
mp = full.mp
roles = full.roles
audit = full.audit
helper = full.helper

VERSION = 'consensus_0.1.0'
OUT_KIND = 'consensus'
OUT_BASE = '41_run_consensus'
BASE = helper.ALLOWED_ROOT / 'Scoring_Function' / 'out'
DEFAULT_INDEX = helper.DEFAULT_INDEX
DEFAULT_ROLES = BASE / 'input_roles' / '05_run_audit_input_roles'
KEYS = ('system_id', 'model', 'seed', 'sample')
GENERATORS = ('af3', 'bt2', 'of3', 'pt2')
# ── 사전 등록 상수 ─────────────────────────────────────────────────────────
NEAR = 2.0            # 과제의 성공 경계. "같은 답"의 기준
TIGHT = 1.0           # 더 조인 합의
MAX_AUTOMORPHISMS = 200   # 자기동형 열거 상한. 넘으면 truncated 로 기록 (06번 파일럿 최대 72)
MIN_COMMON_CA = 20    # 정렬에 쓸 공통 CA 최소 수. 미만이면 시스템 전체 skip
# 첫 pose 에서 이 사유가 나오면 시스템 전체를 skip 합니다(21번과 같은 사유, 전체의 1.5%).
SYSTEM_LEVEL_SKIP = {'receptor_role_review', 'no_clean_receptor'}
MAX_ATOMS = full.MAX_ATOMS
FEATURES = ('cons_nn2_total', 'cons_nn2_other_gen', 'cons_gen_agree_2A', 'cons_nn1_total',
            'cons_nearest_dist', 'cons_medoid_dist', 'cons_mean_dist', 'cons_cluster_rank_2A')
DIAGNOSTICS = ('cons_ca_rmsd_mean', 'cons_n_atoms', 'cons_automorphisms',
               'cons_automorphisms_truncated', 'cons_mapping_reused')


def feature_definitions():
    return {
        'cons_nn2_total': {'unit': 'count', 'definition': f'나와 리간드 RMSD < {NEAR}Å 인 다른 pose 수 (0~99).'},
        'cons_nn2_other_gen': {'unit': 'count', 'definition': f'그중 다른 생성기에서 온 pose 수.'},
        'cons_gen_agree_2A': {'unit': 'count', 'definition': f'나와 {NEAR}Å 이내 pose 를 하나라도 가진 다른 생성기 수 (0~3).'},
        'cons_nn1_total': {'unit': 'count', 'definition': f'나와 리간드 RMSD < {TIGHT}Å 인 다른 pose 수.'},
        'cons_nearest_dist': {'unit': 'angstrom', 'definition': '가장 가까운 다른 pose 까지의 리간드 RMSD.'},
        'cons_medoid_dist': {'unit': 'angstrom', 'definition': '시스템 메도이드(거리 합 최소 pose)까지의 리간드 RMSD.'},
        'cons_mean_dist': {'unit': 'angstrom', 'definition': '다른 99개 pose 까지의 평균 리간드 RMSD.'},
        'cons_cluster_rank_2A': {'unit': 'rank', 'definition': f'그리디 {NEAR}Å 군집 후 내 군집의 크기 순위 (1 = 가장 큰 군집).'},
    }


def specification():
    return {
        'schema_version': VERSION,
        'scope': '같은 시스템 pose 100개 사이의 리간드 중원자 RMSD 와 그로부터 유도한 합의 feature.',
        'features': feature_definitions(),
        'diagnostics': {
            'cons_ca_rmsd_mean': '쌍별 Kabsch 정렬 후 수용체 CA RMSD 의 다른 pose 평균 (Å).',
            'cons_n_atoms': '거리에 쓴 리간드 중원자 수(템플릿 기준).',
            'cons_automorphisms': '대칭 보정에 쓴 템플릿 자기동형 수.',
            'cons_automorphisms_truncated': f'자기동형이 {MAX_AUTOMORPHISMS}개를 넘어 잘렸는지.',
            'cons_mapping_reused': '06 매핑을 같은 생성기의 첫 pose 에서 이름으로 재사용했는지.'},
        'method': {
            'frame': '쌍마다 두 pose 의 공통 수용체 CA 로 Kabsch 정렬(기준 pose 없음). CA 는 (수용체 체인 순서, label_seq_id) 로 대응.',
            'atom_order': '06번 원자 대응으로 템플릿 SMILES 순서. 생성기당 첫 pose 만 매핑, 나머지는 원자 이름으로 재사용.',
            'symmetry': f'템플릿 연결성 그래프의 자기동형을 열거(상한 {MAX_AUTOMORPHISMS})하고 순열 중 최소 RMSD.',
            'rmsd': '정렬 후 리간드 중원자 RMSD, 추가 최적화 없음.',
            'clustering': f'그리디: 미배정 pose 중 {NEAR}Å 이웃이 가장 많은 것을 중심으로 삼고 이웃을 같은 군집으로. 동률은 pose 순서.'},
        'stored_matrix': 'pairwise_rmsd.parquet — (system_id, i, j, lig_rmsd, ca_rmsd), i<j. i·j 는 시스템 내 pose 순서(KEYS 정렬).',
        'gt': 'GT·라벨 미사용. test 를 열지 않음.',
        'limitations': [
            '수용체 CA 전체로 정렬하므로 도메인이 움직이는 시스템에서는 포켓 국소 정렬보다 거리가 커질 수 있다.',
            f'자기동형 {MAX_AUTOMORPHISMS}개 초과 리간드는 일부 순열만 보므로 거리가 과대평가될 수 있다(truncated 기록).',
            '공통 CA 가 20개 미만이거나 생성기 간 CA 대응이 안 되는 시스템은 전부 skip 된다.'],
    }


# ── 기하 ────────────────────────────────────────────────────────────────────
def kabsch_apply(P, Q, X):
    """Q 를 P 에 겹치는 강체변환을 구해 X 에 적용합니다. P, Q: (m,3) 대응점. X: (n,3)."""
    import numpy as np
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (Q - qc).T @ (P - pc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    Xa = (X - qc) @ R.T + pc
    Qa = (Q - qc) @ R.T + pc
    ca_rmsd = float(np.sqrt(((Qa - P) ** 2).sum(axis=1).mean()))
    return Xa, ca_rmsd


def automorphisms(smiles):
    """템플릿 연결성 그래프의 자기동형(원자 순열)을 열거합니다. 첫 원소는 항등."""
    mol, _ = mp.template_from_smiles(smiles)
    flat = mp.flatten_graph(mol)
    matches = flat.GetSubstructMatches(flat, uniquify=False, useChirality=False,
                                       maxMatches=MAX_AUTOMORPHISMS)
    perms = [tuple(m) for m in matches]
    ident = tuple(range(flat.GetNumAtoms()))
    if ident in perms:
        perms.remove(ident)
    perms.insert(0, ident)
    truncated = len(matches) >= MAX_AUTOMORPHISMS
    return perms, truncated, flat.GetNumAtoms()


def pairwise_matrices(lig, ca_list, perms):
    """lig: (N, T, 3) 템플릿 순서 리간드. ca_list: pose 별 (m,3) 공통 CA(같은 순서).

    쌍마다 CA 로 정렬한 뒤 자기동형 순열 중 최소 리간드 RMSD. 대칭 행렬 둘을 돌려줍니다.
    """
    import numpy as np
    n = lig.shape[0]
    D = np.zeros((n, n), dtype=np.float64)
    C = np.zeros((n, n), dtype=np.float64)
    perm_arr = np.asarray(perms, dtype=np.int64)          # (P, T)
    for i in range(n):
        Xi = lig[i]
        for j in range(i + 1, n):
            Xj, ca_rmsd = kabsch_apply(ca_list[i], ca_list[j], lig[j])
            # 순열별 RMSD: Xj[perm] 와 Xi 비교
            diff = Xj[perm_arr] - Xi[None, :, :]           # (P, T, 3)
            r = np.sqrt((diff ** 2).sum(axis=2).mean(axis=1))
            D[i, j] = D[j, i] = float(r.min())
            C[i, j] = C[j, i] = ca_rmsd
    return D, C


def greedy_cluster_rank(D, thr):
    """그리디 군집: 미배정 중 이웃이 가장 많은 pose 를 중심으로. 각 pose 의 군집 크기 순위."""
    import numpy as np
    n = D.shape[0]
    adj = (D < thr)
    np.fill_diagonal(adj, False)
    unassigned = np.ones(n, dtype=bool)
    clusters = []
    while unassigned.any():
        deg = (adj & unassigned[None, :]).sum(axis=1)
        deg[~unassigned] = -1
        center = int(np.argmax(deg))                     # 동률은 가장 앞 pose
        members = np.where(unassigned & (adj[center] | (np.arange(n) == center)))[0]
        clusters.append(members)
        unassigned[members] = False
    order = sorted(range(len(clusters)), key=lambda c: (-len(clusters[c]), c))
    rank = np.zeros(n, dtype=np.int64)
    for r, c in enumerate(order, start=1):
        rank[clusters[c]] = r
    return rank


def consensus_rows(D, C, gens):
    """100×100 행렬에서 pose 별 feature 8개와 진단을 만듭니다."""
    import numpy as np
    n = D.shape[0]
    off = ~np.eye(n, dtype=bool)
    gens = np.asarray(gens)
    near = (D < NEAR) & off
    tight = (D < TIGHT) & off
    other = gens[:, None] != gens[None, :]
    medoid = int(np.argmin(D.sum(axis=1)))
    rank = greedy_cluster_rank(D, NEAR)
    rows = []
    for i in range(n):
        agree = len(set(gens[near[i] & other[i]]))
        rows.append({
            'cons_nn2_total': int(near[i].sum()),
            'cons_nn2_other_gen': int((near[i] & other[i]).sum()),
            'cons_gen_agree_2A': int(agree),
            'cons_nn1_total': int(tight[i].sum()),
            'cons_nearest_dist': float(D[i][off[i]].min()),
            'cons_medoid_dist': float(D[i, medoid]),
            'cons_mean_dist': float(D[i][off[i]].mean()),
            'cons_cluster_rank_2A': int(rank[i]),
            'cons_ca_rmsd_mean': float(C[i][off[i]].mean())})
    return rows


# ── 구조 읽기 ───────────────────────────────────────────────────────────────
def read_atom_rows(cif_path, size, mtime, max_bytes):
    """CIF 의 _atom_site 행을 읽습니다. 목록 작성 이후 변경됐으면 거부합니다."""
    import gemmi
    st = os.stat(cif_path)
    if size is not None and int(st.st_size) != int(size):
        raise ValueError('cif_size_changed_since_index')
    if mtime is not None and int(st.st_mtime_ns) != int(mtime):
        raise ValueError('cif_mtime_changed_since_index')
    raw, _ = roles.read_bytes(cif_path, max_bytes)
    block = gemmi.cif.read_string(raw.decode('utf-8')).sole_block()
    return audit.rows(block, '_atom_site.', MAX_ATOMS)


def is_heavy(row):
    import gemmi
    return gemmi.Element(str(row.get('type_symbol') or '').upper()).atomic_number > 1


def xyz_of(row):
    v = [audit.finite_number(row.get(k)) for k in ('Cartn_x', 'Cartn_y', 'Cartn_z')]
    if any(x is None for x in v):
        raise ValueError('invalid_coordinate')
    return v


def ligand_template_from_mapping(atoms, mapping_entry):
    """첫 pose 의 06 매핑에서 (체인, comp) 와 원자이름 -> 템플릿 인덱스 표를 만듭니다."""
    am = mapping_entry.get('atom_mapping') or []
    if not am:
        raise ValueError('no_atom_mapping')
    name_to_t = {}
    chains, comps = set(), set()
    for e in am:
        r = atoms[int(e['output_atom_site_row']) - 1]
        name_to_t[str(e['output_atom_name'])] = int(e['template_atom_index'])
        chains.add(str(r.get('label_asym_id')))
        comps.add(str(r.get('label_comp_id')))
    if len(chains) != 1 or len(comps) != 1:
        raise ValueError('ligand_spans_multiple_chains_or_comps')
    return next(iter(chains)), next(iter(comps)), name_to_t


def ligand_coords_by_name(atoms, chain, comp, name_to_t, n_template):
    """이름으로 리간드 좌표를 템플릿 순서로 모읍니다. 이름 집합이 다르면 None."""
    import numpy as np
    found = {}
    for r in atoms:
        if str(r.get('label_asym_id')) != chain or str(r.get('label_comp_id')) != comp:
            continue
        if not is_heavy(r):
            continue
        nm = str(r.get('label_atom_id'))
        if nm in found:
            return None                                   # 같은 이름이 둘 — altloc 등
        found[nm] = xyz_of(r)
    if set(found) != set(name_to_t):
        return None
    out = np.full((n_template, 3), np.nan, dtype=np.float64)
    for nm, t in name_to_t.items():
        out[t] = found[nm]
    if not np.isfinite(out).all():
        return None
    return out


def ligand_coords_from_mapping(atoms, mapping_entry, n_template):
    """매핑을 직접 써서 템플릿 순서 좌표를 만듭니다(재사용 실패 시 경로)."""
    import numpy as np
    out = np.full((n_template, 3), np.nan, dtype=np.float64)
    for e in mapping_entry.get('atom_mapping') or []:
        r = atoms[int(e['output_atom_site_row']) - 1]
        out[int(e['template_atom_index'])] = xyz_of(r)
    if not np.isfinite(out).all():
        raise ValueError('mapping_incomplete')
    return out


def receptor_chains_from_rows(atoms, receptor_rows):
    """첫 pose 의 수용체 행에서 체인 순서(등장 순)를 얻습니다."""
    seen = []
    for rr in receptor_rows:
        c = str(atoms[int(rr) - 1].get('label_asym_id'))
        if c not in seen:
            seen.append(c)
    return seen


def ca_table(atoms, chains):
    """(체인 순위, label_seq_id) -> CA 좌표. 체인 순위는 chains 의 순서."""
    rank = {c: k for k, c in enumerate(chains)}
    out = {}
    for r in atoms:
        c = str(r.get('label_asym_id'))
        if c not in rank or str(r.get('label_atom_id')) != 'CA':
            continue
        if str(r.get('type_symbol') or '').upper() != 'C':
            continue
        key = (rank[c], str(r.get('label_seq_id')))
        if key in out:
            continue                                      # altloc 중복은 첫 것
        out[key] = xyz_of(r)
    return out


# ── 시스템 처리 ─────────────────────────────────────────────────────────────
def pose_id_of(p):
    return f"{p['system_id']}|{p['model']}|{p['seed']}|{p['sample']}"


def blank_row(p, status, reason=None):
    row = {k: p[k] for k in KEYS}
    row.update({'pose_id': pose_id_of(p), 'schema_version': VERSION, 'pose_index': None,
                'status': status, 'skip_reasons_json': audit.encoded([reason] if reason else []),
                'error_message': None})
    row.update(dict.fromkeys(FEATURES + DIAGNOSTICS))
    return row


def process_system(system, poses, entities, ligand_entity, max_bytes, timing):
    """한 시스템의 pose 전부를 읽어 100×100 행렬과 pose 별 feature 를 냅니다."""
    import numpy as np
    poses = sorted(poses, key=lambda p: (p['model'], int(p['seed']), int(p['sample'])))
    rows = [blank_row(p, 'pending') for p in poses]
    for k, r in enumerate(rows):
        r['pose_index'] = k
    smiles = ((ligand_entity or {}).get('canonical_smiles')
              or (ligand_entity or {}).get('smiles'))
    if not smiles:
        for r in rows:
            r.update(status='skipped', skip_reasons_json=audit.encoded(['no_template_smiles']))
        return rows, []
    if isinstance(entities, tuple) and entities and entities[0] == 'error':
        for r in rows:
            r.update(status='skipped', skip_reasons_json=audit.encoded(['input_inspect_error']),
                     error_message=str(entities[1])[:300])
        return rows, []
    try:
        perms, truncated, n_template = automorphisms(smiles)
    except Exception as exc:
        for r in rows:
            r.update(status='error', error_message=f'automorphism: {type(exc).__name__}: {exc}')
        return rows, []

    # 생성기별 첫 pose 매핑 캐시: gen -> (chain, comp, name_to_t, receptor_chains)
    cache = {}
    lig = [None] * len(poses)
    ca_tabs = [None] * len(poses)
    # 시스템 수준 skip 사유(수용체 역할 보류 등)가 첫 pose 에서 나오면 나머지 99개에
    # map_pose 를 돌리지 않고 같은 사유로 skip 합니다(표본에서 pose 100개 전부 돌린 뒤
    # skip 하는 낭비를 봤습니다).
    system_skip = None
    for k, p in enumerate(poses):
        r = rows[k]
        if system_skip:
            r.update(status='skipped', skip_reasons_json=audit.encoded(system_skip))
            continue
        t0 = time.perf_counter()
        try:
            atoms = read_atom_rows(p['input_path'], p.get('file_size_bytes'),
                                   p.get('file_mtime_ns'), max_bytes)
            gen = p['model']
            reused = False
            coords = None
            if gen in cache:
                chain, comp, name_to_t, rchains = cache[gen]
                coords = ligand_coords_by_name(atoms, chain, comp, name_to_t, n_template)
                reused = coords is not None
            if coords is None:
                t1 = time.perf_counter()
                rec_rows, lig_rows, mapping_entry, reasons, _sha = full.map_pose(
                    p['input_path'], p.get('file_size_bytes'), p.get('file_mtime_ns'),
                    entities, ligand_entity, max_bytes)
                timing['map_pose_s'] += time.perf_counter() - t1
                timing['map_pose_n'] += 1
                if reasons:
                    r.update(status='skipped', skip_reasons_json=audit.encoded(reasons))
                    if set(reasons) & SYSTEM_LEVEL_SKIP:
                        system_skip = list(reasons)
                    continue
                if not (mapping_entry.get('atom_mapping')):
                    r.update(status='skipped', skip_reasons_json=audit.encoded(
                        [f"mapping:{mapping_entry.get('ligand_status')}"]))
                    continue
                if len(mapping_entry['atom_mapping']) != n_template:
                    r.update(status='skipped', skip_reasons_json=audit.encoded(['mapping_partial']))
                    continue
                chain, comp, name_to_t = ligand_template_from_mapping(atoms, mapping_entry)
                rchains = receptor_chains_from_rows(atoms, rec_rows)
                if gen not in cache:
                    cache[gen] = (chain, comp, name_to_t, rchains)
                coords = ligand_coords_from_mapping(atoms, mapping_entry, n_template)
            lig[k] = coords
            ca_tabs[k] = ca_table(atoms, rchains)
            r['cons_mapping_reused'] = bool(reused)
            r['cons_n_atoms'] = int(n_template)
            r['cons_automorphisms'] = int(len(perms))
            r['cons_automorphisms_truncated'] = bool(truncated)
            r['status'] = 'read'
        except Exception as exc:
            r.update(status='error', error_message=f'{type(exc).__name__}: {exc}'[:300])
        finally:
            timing['read_s'] += time.perf_counter() - t0

    ok = [k for k in range(len(poses)) if rows[k]['status'] == 'read']
    if len(ok) < 2:
        for k in ok:
            rows[k].update(status='skipped', skip_reasons_json=audit.encoded(['fewer_than_2_poses']))
        return rows, []
    # 공통 CA: 읽힌 pose 전부에 있는 키만
    common = set(ca_tabs[ok[0]])
    for k in ok[1:]:
        common &= set(ca_tabs[k])
    if len(common) < MIN_COMMON_CA:
        for k in ok:
            rows[k].update(status='skipped', skip_reasons_json=audit.encoded(
                [f'common_ca_lt_{MIN_COMMON_CA}:{len(common)}']))
        return rows, []
    keys = sorted(common)
    ca_list = [np.asarray([ca_tabs[k][key] for key in keys], dtype=np.float64) for k in ok]
    L = np.stack([lig[k] for k in ok], axis=0)
    gens = [poses[k]['model'] for k in ok]
    t2 = time.perf_counter()
    D, C = pairwise_matrices(L, ca_list, perms)
    timing['pairwise_s'] += time.perf_counter() - t2
    feats = consensus_rows(D, C, gens)
    for local, k in enumerate(ok):
        rows[k].update(feats[local])
        rows[k]['status'] = 'computed'
    pair_rows = []
    idx = [rows[k]['pose_index'] for k in ok]
    for a in range(len(ok)):
        for b in range(a + 1, len(ok)):
            pair_rows.append({'system_id': system, 'i': idx[a], 'j': idx[b],
                              'lig_rmsd': round(float(D[a, b]), 4),
                              'ca_rmsd': round(float(C[a, b]), 4)})
    return rows, pair_rows


# ── 샤드 / 병합 ─────────────────────────────────────────────────────────────
def ensure_dir(path):
    p = helper.checked_path(path)
    p.mkdir(parents=True, exist_ok=True)
    if not p.is_dir():
        raise RuntimeError(f'디렉터리가 아닙니다: {p}')
    return p


def out_dir(tag):
    return ensure_dir(BASE / OUT_KIND / (OUT_BASE + (f'_{tag}' if tag else '')))


def load_index_systems(index_run):
    import pyarrow.parquet as pq
    cols = [*KEYS, 'input_path', 'file_size_bytes', 'file_mtime_ns', 'manifest_path',
            'manifest_sha256', 'status']
    by_system = {}
    for batch in pq.ParquetFile(index_run / 'pose_index.parquet').iter_batches(
            batch_size=20000, columns=cols, use_threads=False):
        for r in batch.to_pylist():
            if r['status'] == 'ok':
                by_system.setdefault(r['system_id'], []).append(r)
    return by_system


def select_systems(all_systems, max_systems):
    """표본 실행용. 전체를 고르게 솎습니다(앞쪽만 뽑지 않습니다)."""
    if not max_systems or max_systems >= len(all_systems):
        return list(all_systems)
    step = len(all_systems) / max_systems
    return [all_systems[int(i * step)] for i in range(max_systems)]


def write_parquet(path, frame):
    buf = io.BytesIO()
    frame.to_parquet(buf, engine='pyarrow', index=False, compression='snappy')
    with helper.checked_path(path).open('xb') as handle:
        handle.write(buf.getvalue())


def run_shard(args):
    import pandas as pd
    out = out_dir(args.tag)
    shards = ensure_dir(out / 'shards')
    ensure_dir(out / 'tmp'); ensure_dir(out / 'cache')
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    shard_path = shards / f'shard_{args.shard_index:04d}.parquet'
    pair_path = shards / f'pairs_{args.shard_index:04d}.parquet'
    done_marker = shards / f'shard_{args.shard_index:04d}.done'
    if done_marker.exists() and shard_path.exists() and pair_path.exists():
        print(f'SHARD {args.shard_index}: 이미 완료되어 건너뜁니다(resume).', flush=True)
        return 0
    for p in (shard_path, pair_path):
        if p.exists() and not done_marker.exists():
            helper.checked_path(p).unlink()
            print(f'SHARD {args.shard_index}: 불완전 파일 제거 후 재생성합니다: {p.name}', flush=True)
    started = time.perf_counter()
    max_bytes = args.max_cif_mib * 1024 ** 2

    by_system = load_index_systems(args.index_run)
    all_systems = select_systems(sorted(by_system), args.max_systems)
    my_systems = [s for i, s in enumerate(all_systems) if i % args.num_shards == args.shard_index]
    ligand_entity = {}
    with (args.roles_run / 'input_entities.csv').open(newline='', encoding='utf-8') as handle:
        for r in csv.DictReader(handle):
            if r.get('input_kind') == 'ligand':
                ligand_entity.setdefault(r['system_id'], r)
    print(f'SHARD {args.shard_index}/{args.num_shards}: 시스템 {len(my_systems)}개', flush=True)

    rows, pairs = [], []
    status_counter = Counter()
    timing = Counter()
    for n_done, system in enumerate(my_systems, start=1):
        try:
            meta_src = by_system[system][0]
            meta = {'manifest_path': meta_src['manifest_path'],
                    'manifest_sha256': meta_src['manifest_sha256']}
            _r, ents, _d = roles.inspect_input(system, meta, max_bytes, 30)
        except Exception as exc:
            ents = ('error', f'{type(exc).__name__}: {exc}')
        sys_rows, sys_pairs = process_system(system, by_system[system], ents,
                                             ligand_entity.get(system), max_bytes, timing)
        rows.extend(sys_rows)
        pairs.extend(sys_pairs)
        for r in sys_rows:
            status_counter[r['status']] += 1
        if n_done % 5 == 0 or n_done == len(my_systems):
            el = time.perf_counter() - started
            print(f'SHARD {args.shard_index}: 시스템 {n_done}/{len(my_systems)} '
                  f'({el:.0f}s, 읽기 {timing["read_s"]:.0f}s, 매핑 {timing["map_pose_n"]}회 '
                  f'{timing["map_pose_s"]:.0f}s, 쌍별 {timing["pairwise_s"]:.0f}s)', flush=True)

    write_parquet(shard_path, pd.DataFrame(rows))
    pair_frame = pd.DataFrame(pairs, columns=['system_id', 'i', 'j', 'lig_rmsd', 'ca_rmsd'])
    if len(pair_frame):
        pair_frame = pair_frame.astype({'i': 'int16', 'j': 'int16',
                                        'lig_rmsd': 'float32', 'ca_rmsd': 'float32'})
    write_parquet(pair_path, pair_frame)
    meta = {'shard_index': args.shard_index, 'num_shards': args.num_shards,
            'systems': len(my_systems), 'poses': len(rows), 'pairs': len(pairs),
            'status_counts': dict(status_counter), 'timing': dict(timing),
            'elapsed_seconds': time.perf_counter() - started}
    helper.write_json(done_marker, meta)
    print('SHARD STATUS:', 'OK' if status_counter.get('error', 0) == 0 else 'HAS_ERRORS', flush=True)
    print('SHARD POSES:', len(rows), '| COMPUTED:', status_counter.get('computed', 0),
          '| SKIPPED:', status_counter.get('skipped', 0),
          '| ERRORS:', status_counter.get('error', 0), flush=True)
    return 0


def run_merge(args):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    out = out_dir(args.tag)
    shards = out / 'shards'
    files = sorted(shards.glob('shard_*.parquet'))
    pair_files = sorted(shards.glob('pairs_*.parquet'))
    if not files:
        raise FileNotFoundError('병합할 샤드 parquet 이 없습니다.')
    started = time.perf_counter()
    merged = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if merged.duplicated(list(KEYS)).any():
        raise RuntimeError('샤드 병합에 pose 식별자 중복이 있습니다.')
    merged = merged.sort_values(list(KEYS), kind='mergesort').reset_index(drop=True)
    write_parquet(out / 'consensus_features.parquet', merged)
    pairs = pd.concat([pd.read_parquet(f) for f in pair_files], ignore_index=True) \
        if pair_files else pd.DataFrame(columns=['system_id', 'i', 'j', 'lig_rmsd', 'ca_rmsd'])
    write_parquet(out / 'pairwise_rmsd.parquet', pairs)

    idx_total = 0
    for batch in pq.ParquetFile(args.index_run / 'pose_index.parquet').iter_batches(
            batch_size=50000, columns=['status'], use_threads=False):
        idx_total += sum(1 for s in batch.column('status').to_pylist() if s == 'ok')
    status_counter = Counter(merged['status'])
    computed = merged[merged['status'] == 'computed']

    # ── 시스템 내 분산 검사 — 이번 사이클의 재발 방지 장치 ───────────────────
    variance = {}
    if len(computed):
        g = computed.groupby('system_id')
        for f in FEATURES:
            nun = g[f].nunique(dropna=True)
            variance[f] = {'constant_share': round(float((nun <= 1).mean()), 4),
                           'systems': int(nun.size)}
    worst = max((v['constant_share'] for v in variance.values()), default=0.0)

    skip_reasons = Counter()
    for s in merged.loc[merged['status'] == 'skipped', 'skip_reasons_json']:
        for reason in json.loads(s or '[]'):
            skip_reasons[reason] += 1
    reused = (computed['cons_mapping_reused'].astype(float).mean()
              if len(computed) else None)
    audit.save_csv(out / 'pose_status.csv',
                   merged[[*KEYS, 'pose_id', 'status', 'skip_reasons_json', 'error_message']]
                   .to_dict('records'),
                   (*KEYS, 'pose_id', 'status', 'skip_reasons_json', 'error_message'))
    helper.write_json(out / 'feature_spec.json', specification())
    report = {
        'version': VERSION, 'mode': 'merge', 'output_dir': str(out),
        'shards_merged': len(files), 'poses_merged': int(len(merged)),
        'index_ok_poses': idx_total, 'completeness_ok': bool(len(merged) == idx_total),
        'status_counts': dict(status_counter), 'skip_reasons': dict(skip_reasons),
        'pairs_rows': int(len(pairs)),
        'systems_computed': int(computed['system_id'].nunique()) if len(computed) else 0,
        'mapping_reused_share': (round(float(reused), 4) if reused is not None else None),
        'automorphisms_truncated_poses': int(computed['cons_automorphisms_truncated'].sum())
        if len(computed) else 0,
        'within_system_variance': variance,
        'within_system_variance_worst_constant_share': round(float(worst), 4),
        'variance_guard_note': ('feature 가 시스템의 절반 넘게 상수면 pose 순위에 못 쓴다. '
                                '합의 feature 는 매우 쉬운 시스템(100개 전부 2Å 이내)에서 '
                                'nn2_total=99 로 상수가 되는 것이 정상이므로 그 비율을 본다.'),
        'summary': {f: {'mean': round(float(computed[f].mean()), 4),
                        'median': round(float(computed[f].median()), 4)}
                    for f in FEATURES} if len(computed) else {},
        'elapsed_seconds': time.perf_counter() - started,
    }
    helper.write_json(out / 'merge_report.json', report)
    ok = report['completeness_ok'] or args.allow_partial
    helper.write_json(out / 'RUN_COMPLETE.json', {
        'version': VERSION, 'status': 'CONSENSUS_COMPLETE' if ok else 'INCOMPLETE',
        'output_dir': str(out), 'poses': int(len(merged)), 'index_ok_poses': idx_total,
        'computed': status_counter.get('computed', 0),
        'worst_constant_share': round(float(worst), 4)})
    print('MERGE:', 'OK' if ok else 'INCOMPLETE', '| poses', len(merged), '/', idx_total,
          '| computed', status_counter.get('computed', 0),
          '| skipped', status_counter.get('skipped', 0),
          '| errors', status_counter.get('error', 0), flush=True)
    print('매핑 재사용 비율:', report['mapping_reused_share'],
          '| 자기동형 잘림 pose:', report['automorphisms_truncated_poses'], flush=True)
    print('시스템 내 상수 비율 (feature 별):', flush=True)
    for f, v in variance.items():
        print(f"  {f:24s} {v['constant_share']:.4f}", flush=True)
    print('skip 사유:', dict(skip_reasons.most_common(8)), flush=True)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description='pose 간 합의 feature 추출(샤드) / 병합')
    parser.add_argument('--merge', action='store_true', help='샤드 병합 모드')
    parser.add_argument('--num-shards', type=int, default=200)
    parser.add_argument('--shard-index', type=int, default=None)
    parser.add_argument('--index-run', type=Path, default=DEFAULT_INDEX)
    parser.add_argument('--roles-run', type=Path, default=DEFAULT_ROLES)
    parser.add_argument('--max-systems', type=int, default=None,
                        help='표본 실행: 전체에서 고르게 N개 시스템만')
    parser.add_argument('--max-cif-mib', type=int, default=128)
    parser.add_argument('--allow-partial', action='store_true',
                        help='병합: 표본 실행이라 완결성 미달이어도 종료 코드 0')
    parser.add_argument('--tag', type=str, default=None, help='출력 폴더 접미사')
    args = parser.parse_args()
    args.index_run = args.index_run.absolute()
    args.roles_run = args.roles_run.absolute()
    if args.merge:
        sys.exit(run_merge(args))
    if args.shard_index is None:
        env = os.environ.get('SLURM_ARRAY_TASK_ID')
        if env is None:
            parser.error('샤드 인덱스가 필요합니다(--shard-index 또는 SLURM_ARRAY_TASK_ID).')
        args.shard_index = int(env)
    if not (0 <= args.shard_index < args.num_shards):
        parser.error('shard-index 가 num-shards 범위를 벗어났습니다.')
    sys.exit(run_shard(args))


if __name__ == '__main__':
    main()
