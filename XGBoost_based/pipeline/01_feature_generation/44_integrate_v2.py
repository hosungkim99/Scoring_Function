#!/usr/bin/env python3
"""통합 행렬 v2 — 26번 최종 행렬에 새 feature 세 계열(41 합의·42 타당성·43 상호작용)을 붙입니다.

**26번 계약을 그대로 따릅니다** (44_PREP.md)
    26번 결과를 기준 pose 집합으로 삼아 (system_id, model, seed, sample) 로 left join.
    각 입력의 키 집합이 기준과 같은지 검사. 널은 보존. feature 이름은 바꾸지 않음.
    분류는 feature_catalog.csv 로만. 하류(28~40번)는 --matrix 로 이 폴더를 가리키면 됨.

**26번과 다른 점 — 이번 사이클의 재발 방지 장치 둘**

    ① 시스템 내 상수 검사   feature 마다 "시스템 안에서 고유값이 1개인 시스템 비율".
                            CONSTANT_SHARE 이상이면 후보에서 뺀다.
                            리간드 기술자 15개(lig_mol_weight 등)가 여기서 처음으로 걸러진다.
                            29번이 진단하고 33번이 다시 넣었던 그 feature 들이다.
    ② 생성기 꼬리표 검사    시스템 안 분산 중 생성기 간 분산의 비율(η²)을 시스템별로 내고 평균.
                            GEN_LABEL_SHARE 이상이면 후보에서 뺀다 — pose 가 아니라 생성기를
                            가르는 feature 는 규칙 A 가 이미 하는 일을 반복할 뿐이다.
    **기존 63개에도 처음 적용합니다.**

    후보 제외는 **feature_catalog.csv 에서 빼는 것**으로 구현합니다. 하류 select_features 가
    카탈로그 행만 후보로 보므로 하류 코드를 고치지 않아도 됩니다. 전체 목록과 제외 사유는
    feature_catalog_full.csv 에 남깁니다.

**변환 (사전 등록)**
    val_strain_energy_log1p = log1p(max(0, val_strain_energy))   <- 카탈로그에는 이것. 원본은 메타.
    (42번 본실행에서 중앙 34, 평균 300만 — MMFF 발산 꼬리. 트리는 괜찮지만 선형이 쓸 수 없다)

**GT 를 쓰지 않습니다.** 라벨·분할 열은 26번 결과에 이미 있는 것을 그대로 옮깁니다.
검사 둘은 라벨 없이 feature 값만 봅니다.

**추가 제외 규칙 둘 (2026-11-18. 사후 결정이므로 그렇게 표시합니다)**

    v2 를 돌리고 45 second 결과를 본 뒤, 로컬 26 행렬에서 후보 42개의 쌍별 "시스템 내 Spearman"
    과 상수 비율을 다시 측정했습니다. 사전 등록한 규칙이 아니라 결과를 본 뒤 정한 것입니다.
    방향은 "후보를 줄이는" 쪽이고, 줄어든 후보 수만큼 부풀림 문턱이 낮아져
    (N 66 -> 59, σ√(2 ln N) 0.0143 -> 0.0141) 남은 feature 에게 아주 조금 유리해집니다.
    그 차이는 0.0002 로 판정을 바꾸지 않지만, 사후 완화라는 사실은 적어 둡니다.

    ③ 중복(redundant)    같은 정보를 두 번 주는 쌍에서 한쪽만 남깁니다. 측정값(시스템 내 rho):
                           ligand_pocket_probability ~ ligand_pocket_score   +0.998
                           top_pocket_probability    ~ top_pocket_score      +0.997
                           ligand_sasa_complex_A2    ~ ligand_buried_fraction −0.990
                         앞의 둘은 P2Rank 가 score 를 확률로 단조 변환한 것이고, 셋째는
                         isolated SASA 가 시스템 내 거의 상수라 부호만 뒤집힌 같은 열입니다.
                         남기는 쪽은 원본(score)과 크기 정규화된 쪽(fraction)으로 정했습니다.

    ④ 거의 상수(near_constant)   CONSTANT_SHARE 0.99 는 느슨해서, 대부분의 시스템에서 pose 를
                         가르지 못하는 열이 통과했습니다. 측정 상수 비율:
                           lig_short_bonds 0.959 · salt_bridge_pairs 0.955
                           lig_long_bonds 0.945 · lig_internal_clashes 0.640
                         이들은 후보 수만 늘려 부풀림 문턱을 올리는 외에 하는 일이 거의 없습니다.
                         **제외는 측정해서 확인한 이 넷(NEAR_CONSTANT_DROP)만** 합니다.
                         NEAR_CONSTANT_SHARE = 0.60 은 제외 문턱이 아니라 **감시 문턱**입니다 —
                         이 값을 넘는 다른 열은 보고서의 near_constant_watch 에 이름만 남기고
                         후보로 그대로 둡니다(사용자 결정 2026-11-18: "보고만 하고 보류").
                         측정하지 않은 cat9~cat15 를 규칙 하나로 조용히 걷어내지 않으려는 것입니다.
                         lig_internal_clashes 는 36% 시스템에서 변하므로 나머지 셋과 성질이
                         다릅니다. 사용자 결정으로 함께 뺐습니다(2026-11-18).

**v3 에서 더한 추출원 둘 (2026-11-18)**

    46 표준 도구     cat12_posebusters 27열 · cat13_prolif 9열   (tool_features.parquet)
                     41·42·43 의 직접 구현과 같은 질문을 PoseBusters·ProLIF 로 다시 물은 값.
                     전체 생산 완료(460,300/460,300). 둘이 한 parquet 에 있으므로 추출원은
                     하나('tool')로 읽고 분류만 CATEGORY_OVERRIDE 로 가릅니다.
    47 학습된 점수   cat14_learned 3열 · cat15_confidence 8열+8열  (learned_features.parquet)
                     GenScore zero-shot 과 co-folding 자신의 신뢰도.

    **이름 충돌 주의** 기존 cat1_contact 에 pl_min_distance_A · pl_pairs_lt_{3,4,5}A 가 있고
    46 의 ProLIF 열도 pl_HBDonor 처럼 같은 pl_ 접두사를 씁니다. 글자가 똑같은 이름은 없으므로
    26번 계약(이름 불변)을 지켜 그대로 두고 분류로만 가릅니다. 자기 점검에 "feature 이름 중복
    없음" 을 넣어 두었습니다.

    **생성기 안 백분위 변환** conf_* 8열은 생성기마다 척도가 다릅니다(척도 차이를 그대로 두면
    생성기 η² 가드가 그것을 "생성기를 가르는 열" 로 보고 걸러낼 수 있습니다). 그래서
    model 안에서 rank(pct=True) 한 conf_*_pct 8열을 함께 만들고, **원본과 변환을 둘 다**
    후보로 둡니다. log1p 변환(val_strain_energy)이 원본을 카탈로그에서 빼는 것과 다릅니다 —
    어느 쪽이 나은지 선별이 고르게 하려는 것입니다.

**float32 넘침 (2026-11-19. 45 v3 가 여기서 죽었습니다)**

    XGBoost 는 내부에서 float32 로 바꿉니다. 상한은 3.4e38 입니다. 그런데 46 의 두 열이
    그 범위를 넘었습니다.

        pb_mol_pred_energy   최대 |값|  3.43e+103
        pb_energy_ratio      최대 |값|  5.74e+101

    원자가 겹친 pose 에서 MMFF 에너지가 발산하기 때문이고, 42 의 val_strain_energy 가
    중앙 34·평균 300만이었던 것과 같은 원인입니다(PoseBusters 도 같은 힘장을 씁니다).
    증상은 "inf 가 있다" 가 아니라 "너무 큰 유한값이 float32 에서 inf 가 된다" 였습니다.

    ⑤ 부호 보존 log 변환(SIGNED_LOG_TRANSFORMS)   sign(x) × log1p(|x|)
       기존 TRANSFORMS 의 log1p(max(0,x)) 를 쓰면 음수가 0 으로 뭉개집니다. 에너지는
       음수가 정상이므로 부호를 보존해야 합니다. **순서를 보존하는 변환이라 트리에는
       정보 손실이 없습니다**(트리는 크기가 아니라 순서만 봅니다). 원본은 카탈로그에서
       빼고 메타로 남깁니다.

    그리고 자기 점검에 "후보 열이 전부 float32 범위 안" 을 더했습니다. 같은 사고가
    하류(45·28~40·35)에서 다시 나지 않게 44 가 먼저 막습니다.

출력: out/feature_matrix_all/44_run_integrate_v2[_TAG]/
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import time

# common/paths.py 를 위로 올라가며 찾아 불러옵니다. 폴더 깊이가 바뀌어도 이 블록은 그대로입니다.
_paths_file = next((d / 'common' / 'paths.py' for d in Path(__file__).resolve().parents
                    if (d / 'common' / 'paths.py').is_file()), None)
if _paths_file is None:
    raise RuntimeError('common/paths.py 를 찾지 못했습니다. pipeline/ 안에서 실행해야 합니다.')
_paths_spec = importlib.util.spec_from_file_location('pipeline_paths', _paths_file)
_paths = importlib.util.module_from_spec(_paths_spec)
_paths_spec.loader.exec_module(_paths)

_c41_path = _paths.locate('41_consensus_features.py')
_spec = importlib.util.spec_from_file_location('consensus_support', _c41_path)
c41 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c41)
audit = c41.audit
helper = c41.helper

VERSION = 'feature_matrix_v2_0.3.2'
OUT_KIND = 'feature_matrix_all'
OUT_BASE = '44_run_integrate_v2'
BASE = c41.BASE
KEYS = ['system_id', 'model', 'seed', 'sample']
DEFAULT_BASE = BASE / 'feature_matrix_all' / '26_run_integrate_all_final'
DEFAULT_CONSENSUS = BASE / 'consensus' / '41_run_consensus_full' / 'consensus_features.parquet'
DEFAULT_VALIDITY = BASE / 'validity' / '42_run_validity_full' / 'validity_features.parquet'
DEFAULT_INTERACTION = (BASE / 'interaction_geom' / '43_run_interaction_full'
                       / 'interaction_features.parquet')
# v3 추출원. 46 은 전체 생산 병합본, 47 은 전체 실행 병합본.
DEFAULT_TOOL = BASE / 'toolcheck' / '46_run_toolcheck_all' / 'tool_features.parquet'
DEFAULT_LEARNED = BASE / 'learned' / '47_run_learned_all' / 'learned_features.parquet'

# ── 사전 등록 상수 ─────────────────────────────────────────────────────────
CONSTANT_SHARE = 0.99     # 시스템 내 상수 비율이 이 이상이면 후보 제외
GEN_LABEL_SHARE = 0.95    # 생성기 η² 평균이 이 이상이면 후보 제외
# ── 아래 둘은 2026-11-18 사후 추가 (docstring 의 ③④). 사전 등록이 아닙니다 ──
NEAR_CONSTANT_SHARE = 0.60   # 감시 문턱. 넘으면 보고서에 적고, 제외는 하지 않습니다
# 중복: 제외할 열 -> (남길 열, 측정한 시스템 내 rho)
REDUNDANT_DROP = {
    'ligand_pocket_probability': ('ligand_pocket_score', 0.998),
    'top_pocket_probability': ('top_pocket_score', 0.997),
    'ligand_sasa_complex_A2': ('ligand_buried_fraction', -0.990),
}
# 거의 상수로 **제외하는** 열. 측정해서 확인하고 사용자가 승인한 넷뿐입니다
# (상수 비율 lig_short_bonds 0.959 · salt_bridge_pairs 0.955 · lig_long_bonds 0.945
#  · lig_internal_clashes 0.640. 600 시스템 표본, 26 행렬).
NEAR_CONSTANT_DROP = ('lig_short_bonds', 'salt_bridge_pairs',
                      'lig_long_bonds', 'lig_internal_clashes')
# 29번이 진단했던 시스템 내 상수 feature. 검사 ①이 이 15개를 정확히 잡아야 합니다(자기 점검).
EXPECTED_CONSTANTS = ('lig_mol_weight', 'lig_heavy_atoms', 'lig_rotatable_bonds', 'lig_hbd',
                      'lig_hba', 'lig_tpsa', 'lig_logp', 'lig_ring_count', 'lig_aromatic_rings',
                      'lig_fraction_csp3', 'lig_num_heteroatoms', 'lig_formal_charge',
                      'lig_bond_count', 'metal_in_ligand_count', 'metal_observed_count')

# 새 계열. (추출 모듈의 FEATURES 와 같아야 하며 실행 중에 대조합니다)
# ── 46 도구 열 (46_toolcheck.py 의 PB_FEATURES·PL_FEATURES 와 같아야 합니다) ──
_PB_NUMERIC = ('aromatic_ring_maximum_distance_from_plane',
               'double_bond_maximum_distance_from_plane',
               'non_aromatic_ring_maximum_distance_from_plane',
               'mol_pred_energy', 'energy_ratio',
               'longest_bond_relative_length', 'shortest_bond_relative_length',
               'number_long_outlier_bonds', 'number_short_outlier_bonds',
               'most_extreme_relative_angle', 'number_outlier_angles',
               'shortest_noncovalent_relative_distance', 'number_clashes',
               'smallest_distance_protein', 'most_extreme_relative_distance_protein',
               'num_pairwise_clashes_protein', 'volume_overlap_protein')
_PB_CHECKS = ('bond_lengths', 'bond_angles', 'internal_steric_clash',
              'aromatic_ring_flatness', 'double_bond_flatness', 'internal_energy',
              'volume_overlap_with_protein', 'minimum_distance_to_protein',
              'protein_ligand_maximum_distance')
PB_FEATURES = (tuple(f'pb_{c}' for c in _PB_NUMERIC)
               + tuple(f'pbchk_{c}' for c in _PB_CHECKS) + ('pb_pass_count',))
PL_FEATURES = (tuple(f'pl_{c}' for c in ('HBDonor', 'HBAcceptor', 'PiStacking', 'CationPi',
                                         'PiCation', 'XBDonor', 'MetalAcceptor', 'Hydrophobic'))
               + ('pl_total',))
TOOL_FEATURES = PB_FEATURES + PL_FEATURES
# ── 47 열 ──
LS_FEATURES = ('ls_gs_gt_0_0_1', 'ls_gs_gt_1_0_1', 'ls_gs_gt_ft_1_0_1')
CONF_FEATURES = ('conf_iptm', 'conf_ptm', 'conf_rank', 'conf_plddt', 'conf_gpde',
                 'conf_lig_iptm', 'conf_lig_ptm', 'conf_lig_pair_iptm')
LEARNED_FEATURES = LS_FEATURES + CONF_FEATURES
# 한 parquet 에 두 카테고리가 섞여 있으므로 열 단위로 분류를 덮어씁니다.
CATEGORY_OVERRIDE = {**{f: 'cat13_prolif' for f in PL_FEATURES},
                     **{f: 'cat15_confidence' for f in CONF_FEATURES}}
# 추출원에서 아예 버릴 열(기록용 원본값. 행렬을 불리기만 합니다).
SOURCE_DROP = {'learned': ('conf_raw_',)}
# 변환: (원본, 새 이름). 카탈로그에는 새 이름이 들어가고 원본은 메타로 남습니다.
TRANSFORMS = (('val_strain_energy', 'val_strain_energy_log1p'),)
# float32(3.4e38)를 넘는 열. 부호 보존 log 로 눌러 넘침을 없앱니다. 원본은 메타로.
SIGNED_LOG_TRANSFORMS = (('pb_mol_pred_energy', 'pb_mol_pred_energy_slog'),
                         ('pb_energy_ratio', 'pb_energy_ratio_slog'))
FLOAT32_MAX = 3.4028234663852886e38
# 생성기 안 백분위 변환. 원본을 **빼지 않고** 둘 다 후보로 둡니다.
PCT_TRANSFORMS = tuple((c, f'{c}_pct') for c in CONF_FEATURES)

NEW_SOURCES = (
    ('tool', 'cat12_posebusters', TOOL_FEATURES),
    ('learned', 'cat14_learned', LEARNED_FEATURES),
    ('consensus', 'cat9_consensus',
     ('cons_nn2_total', 'cons_nn2_other_gen', 'cons_gen_agree_2A', 'cons_nn1_total',
      'cons_nearest_dist', 'cons_medoid_dist', 'cons_mean_dist', 'cons_cluster_rank_2A')),
    ('validity', 'cat10_validity',
     ('val_angle_dev_rms', 'val_aromatic_flat_max', 'val_double_bond_flat_max',
      'val_stereo_mismatch', 'val_nonbond_min_ratio', 'val_vdw_overlap_frac',
      'val_torsion_energy', 'val_strain_energy')),
    ('interaction', 'cat11_interaction',
     ('int_hbond_count', 'int_hbond_best_angle', 'int_pi_stack_count', 'int_pi_stack_min_dist',
      'int_cation_pi_count', 'int_halogen_bond_count', 'int_metal_coord_count',
      'int_buried_polar_unsat')),
)
# 43번의 수소결합은 두 부분(리간드 공여체 쪽 엄한 기준 / 단백질 공여체 쪽 느슨한 기준)으로도
# 후보에 올립니다. 본실행에서 느슨한 쪽이 5.16/6.33 을 차지해 어느 쪽이 신호인지 가려야 합니다.
EXTRA_CANDIDATES = {'interaction': (('int_hbond_lig_donor_count', 'cat11_interaction'),
                                    ('int_hbond_lig_acceptor_count', 'cat11_interaction'))}
# 새 추출원의 메타 열(feature 로 보지 않음). 접두사가 고유해 충돌하지 않으므로 그대로 보존합니다.
COMMON_META = ('pose_id', 'schema_version', 'status', 'skip_reasons_json', 'error_message')
PREFIXED_META = ('status', 'skip_reasons_json', 'error_message', 'schema_version')


def normalize_keys(df):
    df['system_id'] = df['system_id'].astype(str)
    df['model'] = df['model'].astype(str)
    for k in ('seed', 'sample'):
        df[k] = df[k].astype(int)
    return df


def load_new_source(path, prefix, features, extra_candidates, drop_prefixes=()):
    """새 추출 parquet 를 읽어 키 + feature + 후보 추가분 + 진단(메타) + 접두사 상태 열로 만듭니다."""
    import pandas as pd
    df = normalize_keys(pd.read_parquet(path))
    if df.duplicated(KEYS).any():
        raise ValueError(f'{prefix}: pose 키 중복: {path}')
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f'{prefix}: feature 열이 없습니다: {missing}')
    diag = [c for c in df.columns if c not in KEYS and c not in COMMON_META
            and c not in features and c != 'pose_index'
            and not any(c.startswith(p) for p in drop_prefixes)]
    cand_extra = [name for name, _ in extra_candidates if name in df.columns]
    out = df[KEYS + list(features) + diag].copy()
    for col in PREFIXED_META:
        if col in df.columns:
            out[f'{prefix}_{col}'] = df[col].values
    keys = set(map(tuple, df[KEYS].to_numpy().tolist()))
    return out, diag, cand_extra, keys


def constant_share(frame, codes, feats):
    """feature 마다 시스템 안에서 고유값이 1개(결측 제외)인 시스템 비율."""
    nun = frame[feats].groupby(codes).nunique(dropna=True)
    return {f: float((nun[f] <= 1).mean()) for f in feats}


def generator_eta2(frame, feats):
    """시스템 안 분산 중 생성기 간 분산 비율(η²)의 시스템 평균. 결측은 제외."""
    import numpy as np
    out = {}
    for f in feats:
        sub = frame[['system_id', 'model', f]].dropna(subset=[f])
        if sub.empty:
            out[f] = None
            continue
        by_sys = sub.groupby('system_id')[f].agg(['mean', 'var', 'count'])
        by_sys = by_sys[(by_sys['count'] >= 4) & (by_sys['var'] > 0)]
        if by_sys.empty:
            out[f] = None
            continue
        g = sub.groupby(['system_id', 'model'])[f].agg(['mean', 'count']).reset_index()
        g = g.merge(by_sys[['mean']].rename(columns={'mean': 'sys_mean'}),
                    left_on='system_id', right_index=True, how='inner')
        g['ssb'] = g['count'] * (g['mean'] - g['sys_mean']) ** 2
        ssb = g.groupby('system_id')['ssb'].sum()
        sst = (by_sys['var'] * (by_sys['count'] - 1)).reindex(ssb.index)
        eta = (ssb / sst).replace([np.inf, -np.inf], np.nan).dropna()
        out[f] = (float(eta.mean()) if len(eta) else None)
    return out


def run(args):
    started = time.perf_counter()
    out_name = OUT_BASE + (f'_{args.tag}' if args.tag else '')
    parent = helper.safe_mkdir(BASE / OUT_KIND)
    out = helper.checked_path(parent / out_name)
    if out.exists():
        raise FileExistsError(f'기존 결과를 덮어쓰지 않습니다(--tag로 분리): {out}')
    out.mkdir()
    for name in ('tmp', 'cache'):
        helper.safe_mkdir(out / name)
    for key in ('TMPDIR', 'TMP', 'TEMP'):
        os.environ[key] = str(out / 'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    print('OUTPUT_DIR:', out, flush=True)

    import numpy as np
    import pandas as pd

    # 1) 26번 최종 행렬 + 카탈로그를 기준으로 삼습니다.
    base_matrix = args.base / 'unified_all.parquet'
    base_catalog = args.base / 'feature_catalog.csv'
    for p in (base_matrix, base_catalog):
        if not p.exists():
            raise FileNotFoundError(f'26번 결과가 없습니다: {p}')
    sources = [helper.fingerprint(base_matrix), helper.fingerprint(base_catalog)]
    base = normalize_keys(pd.read_parquet(base_matrix))
    if base.duplicated(KEYS).any():
        raise ValueError('26번 행렬에 pose 키 중복이 있습니다.')
    base_keys = set(map(tuple, base[KEYS].to_numpy().tolist()))
    cat_old = pd.read_csv(base_catalog)
    category_of = dict(zip(cat_old['feature'], cat_old['category']))
    old_feats = [f for f in cat_old['feature'] if f in base.columns]
    print(f'BASE: poses {len(base)} | 기존 feature {len(old_feats)}', flush=True)

    # 2) 새 추출원 세 개를 붙입니다. 없으면(--allow-missing-source) 건너뜁니다.
    merged = base
    attached, key_mismatch, source_info, new_feats, diag_cols = {}, {}, [], [], []
    paths = {'consensus': args.consensus, 'validity': args.validity,
             'interaction': args.interaction, 'tool': args.tool, 'learned': args.learned}
    for prefix, cat, feats in NEW_SOURCES:
        path = paths[prefix]
        if path is None or not Path(path).exists():
            if not args.allow_missing_source:
                raise FileNotFoundError(f'{prefix} 결과가 없습니다: {path}')
            attached[prefix] = False
            print(f'{prefix.upper()}: 결과가 없어 생략합니다.', flush=True)
            continue
        sources.append(helper.fingerprint(Path(path)))
        src, diag, cand_extra, keys = load_new_source(
            Path(path), prefix, feats, EXTRA_CANDIDATES.get(prefix, ()),
            SOURCE_DROP.get(prefix, ()))
        key_mismatch[prefix] = {'missing_in_source': len(base_keys - keys),
                                'extra_in_source': len(keys - base_keys)}
        merged = merged.merge(src, on=KEYS, how='left')
        attached[prefix] = True
        for f in feats:
            category_of[f] = CATEGORY_OVERRIDE.get(f, cat)
            new_feats.append(f)
        for name, c in EXTRA_CANDIDATES.get(prefix, ()):
            if name in cand_extra:
                category_of[name] = c
                new_feats.append(name)
        diag_cols += diag
        source_info.append({'source': prefix, 'path': str(path), 'poses': int(len(src)),
                            'features': len(feats), 'extra_candidates': cand_extra,
                            'diagnostics': len(diag)})
        print(f'{prefix.upper()}: poses {len(src)} | feature {len(feats)} '
              f'| 추가 후보 {cand_extra} | 진단 {len(diag)}', flush=True)
    if merged.duplicated(KEYS).any() or len(merged) != len(base):
        raise RuntimeError('통합 과정에서 행 수·중복이 맞지 않습니다.')

    # 3) 변환.
    transformed = []
    for src_col, new_col in TRANSFORMS:
        if src_col in merged.columns:
            v = merged[src_col].to_numpy(dtype=np.float64, na_value=np.nan)
            merged[new_col] = np.log1p(np.maximum(v, 0.0))
            category_of[new_col] = category_of.get(src_col, 'cat10_validity')
            new_feats = [new_col if f == src_col else f for f in new_feats]
            category_of.pop(src_col, None)       # 원본은 카탈로그에서 뺍니다(메타로 남음)
            transformed.append({'from': src_col, 'to': new_col, 'rule': 'log1p(max(0,x))'})
    # 부호 보존 log — float32 넘침만 없애고 순서는 그대로 둡니다.
    for src_col, new_col in SIGNED_LOG_TRANSFORMS:
        if src_col in merged.columns:
            v = merged[src_col].to_numpy(dtype=np.float64, na_value=np.nan)
            merged[new_col] = np.sign(v) * np.log1p(np.abs(v))
            category_of[new_col] = category_of.get(src_col, 'cat12_posebusters')
            new_feats = [new_col if f == src_col else f for f in new_feats]
            category_of.pop(src_col, None)       # 원본은 카탈로그에서 뺍니다(메타로 남음)
            transformed.append({'from': src_col, 'to': new_col,
                                'rule': 'sign(x)*log1p(|x|)', 'why': 'float32 넘침'})

    # 3-2) 생성기 안 백분위. 원본과 변환을 둘 다 후보로 둡니다(어느 쪽이 나은지 선별이 고른다).
    for src_col, new_col in PCT_TRANSFORMS:
        if src_col in merged.columns:
            merged[new_col] = merged.groupby('model')[src_col].rank(pct=True)
            category_of[new_col] = category_of.get(src_col, 'cat15_confidence')
            new_feats.append(new_col)
            transformed.append({'from': src_col, 'to': new_col,
                                'rule': 'rank(pct=True) within model', 'keeps_source': True})

    all_feats = old_feats + new_feats
    codes = pd.factorize(merged['system_id'], sort=False)[0]

    # 4) 검사 ① 시스템 내 상수, ② 생성기 꼬리표 — 기존·신규 전부에.
    print('검사 ① 시스템 내 상수 비율 …', flush=True)
    const = constant_share(merged, codes, all_feats)
    print('검사 ② 생성기 η² …', flush=True)
    eta2 = generator_eta2(merged, all_feats)
    non_null = {f: int(merged[f].notna().sum()) for f in all_feats}
    nunique = {f: int(merged[f].dropna().nunique()) for f in all_feats}

    full_rows, cand_rows = [], []
    for f in all_feats:
        reason = None
        if non_null[f] == 0:
            reason = 'all_null'
        elif nunique[f] <= 1:
            reason = 'global_constant'
        elif const[f] >= CONSTANT_SHARE:
            reason = 'within_system_constant'
        elif f in REDUNDANT_DROP:
            reason = 'redundant'
        elif f in NEAR_CONSTANT_DROP:
            reason = 'near_constant'
        elif eta2[f] is not None and eta2[f] >= GEN_LABEL_SHARE:
            reason = 'generator_label'
        row = {'feature': f, 'category': category_of[f],
               'non_null': non_null[f], 'null': int(len(merged) - non_null[f]),
               'coverage': round(non_null[f] / len(merged), 4),
               'constant_share': round(const[f], 4),
               'generator_eta2': (round(eta2[f], 4) if eta2[f] is not None else None),
               'candidate': reason is None, 'exclude_reason': reason,
               'is_new': f in new_feats}
        full_rows.append(row)
        if reason is None:
            cand_rows.append({k: row[k] for k in ('feature', 'category', 'non_null', 'null',
                                                   'coverage')})
    # 제외하지 않았지만 감시 문턱을 넘은 열. (feature, 상수 비율) 로 보고서에 남깁니다.
    near_watch = sorted(((r['feature'], r['constant_share']) for r in full_rows
                         if r['candidate'] and r['constant_share'] is not None
                         and r['constant_share'] >= NEAR_CONSTANT_SHARE),
                        key=lambda x: -x[1])
    full_rows.sort(key=lambda r: (r['category'], r['feature']))
    cand_rows.sort(key=lambda r: (r['category'], r['feature']))
    audit.save_csv(out / 'feature_catalog.csv', cand_rows,
                   ('feature', 'category', 'non_null', 'null', 'coverage'))
    audit.save_csv(out / 'feature_catalog_full.csv', full_rows,
                   ('feature', 'category', 'non_null', 'null', 'coverage', 'constant_share',
                    'generator_eta2', 'candidate', 'exclude_reason', 'is_new'))

    # 5) 군별 커버리지·상태 분포 (26번과 같은 형식).
    cat_rows = []
    for cat in sorted({r['category'] for r in cand_rows}):
        cols = [r['feature'] for r in cand_rows if r['category'] == cat]
        fullc = int(merged[cols].notna().all(axis=1).sum())
        cat_rows.append({'category': cat, 'features': len(cols), 'poses_all_features': fullc,
                         'coverage': round(fullc / len(merged), 4)})
    audit.save_csv(out / 'category_coverage.csv', cat_rows,
                   ('category', 'features', 'poses_all_features', 'coverage'))
    status_rows = []
    for col in [c for c in merged.columns if c.endswith('_status')]:
        for value, n in Counter(merged[col].fillna('(null)')).most_common():
            status_rows.append({'column': col, 'value': str(value), 'count': int(n)})
    audit.save_csv(out / 'status_breakdown.csv', status_rows, ('column', 'value', 'count'))

    # 6) 자기 점검.
    checks = []

    def record(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        print(f"  [{'OK ' if ok else 'FAIL'}] {name} — {detail}", flush=True)

    print('*** 자기 점검 ***', flush=True)
    record('행 수 == 26번', len(merged) == len(base), f'{len(merged)} vs {len(base)}')
    record('키 중복 0', not merged.duplicated(KEYS).any(), '')
    keys_ok = all(v['missing_in_source'] == 0 and v['extra_in_source'] == 0
                  for v in key_mismatch.values())
    record('새 추출원 키 집합 == 기준', keys_ok, json.dumps(key_mismatch, ensure_ascii=False))
    same = True
    for f in old_feats:
        a = base[f].to_numpy(); b = merged[f].to_numpy()
        if a.dtype.kind in 'fc' or b.dtype.kind in 'fc':
            a = pd.to_numeric(base[f], errors='coerce').to_numpy(dtype=np.float64)
            b = pd.to_numeric(merged[f], errors='coerce').to_numpy(dtype=np.float64)
            eq = np.array_equal(a, b, equal_nan=True)
        else:
            eq = base[f].equals(merged[f])
        if not eq:
            same = False
            break
    record('기존 feature 값이 26번과 동일', same, f'{len(old_feats)}개 열 대조')
    found_const = sorted(r['feature'] for r in full_rows
                         if r['exclude_reason'] == 'within_system_constant')
    expected = sorted(EXPECTED_CONSTANTS)
    record('검사①이 리간드 기술자 15개를 잡음', set(expected) <= set(found_const),
           f'잡힌 {len(found_const)}개: {found_const}')
    found_near = sorted(r['feature'] for r in full_rows
                        if r['exclude_reason'] == 'near_constant')
    record('검사④가 거의 상수 넷을 잡음', set(NEAR_CONSTANT_DROP) == set(found_near),
           f'잡힌 {len(found_near)}개: {found_near}')
    # 감시 목록: 문턱을 넘지만 제외하지 않은 열. 사람이 보고 다음 사이클에서 정합니다.
    record('감시 목록 기록', True, f'{len(near_watch)}개: {near_watch}')
    found_red = sorted(r['feature'] for r in full_rows if r['exclude_reason'] == 'redundant')
    record('검사③이 중복 셋을 잡음', set(REDUNDANT_DROP) == set(found_red),
           f'잡힌 {len(found_red)}개: {found_red}')
    kept_partners = [v[0] for v in REDUNDANT_DROP.values()]
    record('중복 쌍의 남길 쪽은 후보에 있음',
           all(any(r['feature'] == k and r['candidate'] for r in full_rows) for k in kept_partners),
           str(kept_partners))
    over = []
    for r in cand_rows:
        v = merged[r['feature']].to_numpy(dtype=np.float64, na_value=np.nan)
        fin = v[np.isfinite(v)]
        mx = float(np.abs(fin).max()) if fin.size else 0.0
        if mx > FLOAT32_MAX or np.isinf(v).any():
            over.append({'feature': r['feature'], 'max_abs_finite': mx,
                         'inf_count': int(np.isinf(v).sum())})
    record('후보 열이 전부 float32 범위 안', not over,
           (f'넘는 열 {len(over)}개: {[o["feature"] for o in over]}' if over else
            f'{len(cand_rows)}개 확인 (상한 {FLOAT32_MAX:.3g})'))
    dup_names = sorted({f for f in all_feats if all_feats.count(f) > 1})
    record('feature 이름 중복 없음', not dup_names, str(dup_names))
    for cat_name, n_expect, pfx in (('cat12_posebusters', len(PB_FEATURES), 'tool'),
                                    ('cat13_prolif', len(PL_FEATURES), 'tool'),
                                    ('cat14_learned', len(LS_FEATURES), 'learned'),
                                    ('cat15_confidence', len(CONF_FEATURES) * 2, 'learned')):
        got = sorted(r['feature'] for r in full_rows if r['category'] == cat_name)
        ok = (len(got) == n_expect) if attached.get(pfx) else (len(got) == 0)
        record(f'{cat_name} 열 {n_expect}개', ok, f'{len(got)}개 (추출원 {attached.get(pfx)})')
    gen_label = [r['feature'] for r in full_rows if r['exclude_reason'] == 'generator_label']
    record('검사② 생성기 꼬리표', True, f'{len(gen_label)}개: {gen_label} (0개여도 정상)')
    uncat = [c for c in merged.columns if c not in category_of and c not in KEYS
             and c not in base.columns and c not in diag_cols
             and not c.endswith(('_status', '_skip_reasons_json', '_error_message',
                                 '_schema_version'))
             and c not in [t['from'] for t in transformed]]
    record('미분류 열 없음', not uncat, str(uncat))
    failed = [c['check'] for c in checks if not c['ok']]

    # 7) 저장.
    buf = io.BytesIO()
    merged.to_parquet(buf, engine='pyarrow', index=False, compression='snappy')
    with helper.checked_path(out / 'unified_all.parquet').open('xb') as handle:
        handle.write(buf.getvalue())

    changed = []
    for source in sources:
        try:
            info = Path(source['path']).stat()
            if (info.st_size, info.st_mtime_ns) != (source['size_bytes'], source['mtime_ns']):
                changed.append(source['path'])
        except OSError:
            changed.append(source['path'])
    all_present = all(attached.get(p, False) for p, _, _ in NEW_SOURCES)
    status = ('INTEGRATION_COMPLETE' if (not failed and not changed and all_present)
              else 'CHECK_REQUIRED')
    n_cand_old = sum(1 for r in full_rows if r['candidate'] and not r['is_new'])
    n_cand_new = sum(1 for r in full_rows if r['candidate'] and r['is_new'])
    excluded = Counter(r['exclude_reason'] for r in full_rows if r['exclude_reason'])
    report = {
        'version': VERSION, 'status': status, 'output_dir': str(out),
        'base': str(args.base), 'inputs': source_info, 'sources': sources,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'python': sys.executable, 'pandas': pd.__version__,
        'poses': int(len(merged)), 'systems': int(merged['system_id'].nunique()),
        'attached': attached, 'all_new_sources_present': all_present,
        'key_mismatch': key_mismatch, 'key_sets_match': keys_ok,
        'constants': {'CONSTANT_SHARE': CONSTANT_SHARE, 'GEN_LABEL_SHARE': GEN_LABEL_SHARE,
                      'NEAR_CONSTANT_SHARE': NEAR_CONSTANT_SHARE,
                      'REDUNDANT_DROP': {k: list(v) for k, v in REDUNDANT_DROP.items()}},
        'float32_overflow_candidates': over,
        'signed_log_transforms': [list(x) for x in SIGNED_LOG_TRANSFORMS],
        'near_constant_drop': list(NEAR_CONSTANT_DROP),
        'near_constant_watch': [[f, s] for f, s in near_watch],
        'post_hoc_rules': ['redundant 와 near_constant 는 2026-11-18 사후 추가. 사전 등록이 아님.',
                           '후보가 줄어 부풀림 문턱이 0.0143 -> 0.0141 로 낮아짐(사후 완화).',
                           'near_constant 제외는 측정·승인한 4개만. NEAR_CONSTANT_SHARE 를 넘는 '
                           '나머지는 near_constant_watch 에 적고 후보로 둔다(보고만 하고 보류).'],
        'transforms': transformed,
        'features_total': len(all_feats), 'candidates': len(cand_rows),
        'candidates_old': n_cand_old, 'candidates_new': n_cand_new,
        'excluded_by_reason': dict(excluded),
        'excluded_features': [{'feature': r['feature'], 'reason': r['exclude_reason'],
                               'constant_share': r['constant_share'],
                               'generator_eta2': r['generator_eta2']}
                              for r in full_rows if r['exclude_reason']],
        'generator_eta2_top': sorted(
            [{'feature': r['feature'], 'eta2': r['generator_eta2']}
             for r in full_rows if r['generator_eta2'] is not None],
            key=lambda x: -x['eta2'])[:10],
        'category_coverage': cat_rows, 'selfcheck': checks, 'selfcheck_failed': failed,
        'changed_sources': changed, 'elapsed_seconds': time.perf_counter() - started,
        'policy': ['26번 계약 유지: 널 보존, 이름 불변, 분류는 카탈로그로.',
                   '후보 제외는 feature_catalog.csv 에서 빼는 것으로 구현(하류 호환). '
                   '전체와 사유는 feature_catalog_full.csv.',
                   '검사 둘은 라벨을 쓰지 않는다.']}
    helper.write_json(out / 'integration_report.json', report)
    helper.write_json(out / 'RUN_COMPLETE.json', {
        'status': status, 'poses': int(len(merged)),
        'candidates': len(cand_rows), 'candidates_old': n_cand_old,
        'candidates_new': n_cand_new, 'excluded_by_reason': dict(excluded),
        'all_new_sources_present': all_present, 'selfcheck_failed': failed,
        'sources_unchanged': not changed})
    print('', flush=True)
    print('STATUS:', status, flush=True)
    print(f'POSES {len(merged)} | feature 전체 {len(all_feats)} | 후보 {len(cand_rows)} '
          f'(기존 {n_cand_old} + 신규 {n_cand_new})', flush=True)
    print('제외 사유:', dict(excluded), flush=True)
    for r in cat_rows:
        print(f"  {r['category']:<20} features={r['features']:<3} 전부있는pose={r['poses_all_features']:>7} "
              f"({r['coverage']:.1%})", flush=True)
    print('생성기 η² 상위 5:', [(x['feature'], x['eta2']) for x in report['generator_eta2_top'][:5]],
          flush=True)
    return 0 if status == 'INTEGRATION_COMPLETE' else 2


def main():
    parser = argparse.ArgumentParser(
        description='통합 행렬 v3 — 26번 + 41·42·43 + 46(도구) + 47(학습된 점수·신뢰도) + 검사 넷')
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE, help='26번 최종 폴더')
    parser.add_argument('--consensus', type=Path, default=DEFAULT_CONSENSUS)
    parser.add_argument('--validity', type=Path, default=DEFAULT_VALIDITY)
    parser.add_argument('--interaction', type=Path, default=DEFAULT_INTERACTION)
    parser.add_argument('--tool', type=Path, default=DEFAULT_TOOL,
                        help='46 전체 병합본(cat12·cat13).')
    parser.add_argument('--learned', type=Path, default=DEFAULT_LEARNED,
                        help='47 전체 병합본(cat14·cat15).')
    parser.add_argument('--allow-missing-source', action='store_true',
                        help='새 추출원이 없어도 진행(로컬 점검용). 상태는 CHECK_REQUIRED.')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--tag', type=str, default=None)
    args = parser.parse_args()
    args.base = args.base.absolute()
    sys.exit(run(args))


if __name__ == '__main__':
    main()
