# FEATURES.md — feature 이름·정의·주는 정보

각 스크립트의 `feature_definitions()` 와 출력 폴더의 `feature_spec.json` 에서 모았습니다.
**정의의 출처는 코드입니다** — 이 문서와 코드가 다르면 코드가 맞습니다.

category 1~8 이 과정 A(63개 확정), 합의·타당성·상호작용이 다음 사이클의 추가분입니다.

| 계열 | 번호 | 개수 | 주는 정보 |
|---|---|---|---|
| cat1 접촉·거리 | 07 (08 확대) | 13 | 리간드가 단백질에 **얼마나 가까이 얼마나 많이** 닿나 |
| cat2 상호작용·반발 | 16 | 5 | 닿는 것이 **어떤 성질**인가 (수소결합·소수성·충돌·염다리·방향족) |
| cat3 표면·매몰 | 11 | 7 | 리간드가 **얼마나 묻혔나** (포켓 안이냐 표면이냐) |
| cat4 리간드 내부구조 | 15 | 8 | pose 의 **결합 길이·내부 충돌**이 멀쩡한가 |
| cat5 포켓 적합성 | 14 | 7 | 리간드가 **P2Rank 가 찾은 포켓**에 앉았나 |
| cat6/7 물·금속 | 13 | 8 | 물 매개·금속 배위가 있나 |
| cat8 리간드 고유 | 12 | 12 | **pose 와 무관한** 리간드 자체 성질 (시스템 내 상수) |
| gnina docking score | 27 (23 smoke) | 3 | 기존 docking 점수의 판단 |
| 합의 (consensus) | 41 | 8 | 같은 시스템의 **다른 99개 pose 와 얼마나 일치**하나 |
| 타당성 (validity) | 42 | 8 | pose 가 **화학적으로** 멀쩡한가 |
| 상호작용 기하 | 43 | 8 | **무엇이 어떤 각도로** 닿나 |

---

## cat1 — 접촉·거리 (07번, 13개)

`08번` 이 같은 13개를 전체 100 pose 로 확대하고, `01번` 파일럿도 같은 13개를 냅니다
(파일럿의 정의 문구만 영어입니다 — 같은 feature 입니다).

| 이름 | 단위 | 정의 |
|---|---|---|
| `pl_min_distance_A` | Å | 선택한 단백질·리간드 중원자 사이 최소 거리 |
| `pl_pairs_lt_3A` / `_4A` / `_5A` | 개 | 거리 < 3/4/5Å 인 단백질-리간드 원자쌍 수 |
| `ligand_atoms_lt_3A` / `_4A` / `_5A` | 개 | 어떤 단백질 원자와 거리 < 3/4/5Å 인 리간드 원자 수 |
| `protein_atoms_lt_3A` / `_4A` / `_5A` | 개 | 어떤 리간드 원자와 거리 < 3/4/5Å 인 단백질 원자 수 |
| `protein_residues_lt_3A` / `_4A` / `_5A` | 개 | 그 단백질 원자를 가진 잔기 수 |

**`pl_min_distance_A` 는 최종 7개에 들어갔습니다.**

## cat2 — 상호작용·반발 (16번, 5개)

| 이름 | 단위 | 정의 |
|---|---|---|
| `potential_hbond_pairs` | 개 | 리간드 N/O 와 수용체 N/O 가 3.5Å 이내인 원자쌍 수. 수소가 없어 **potential** |
| `hydrophobic_pairs` | 개 | 리간드 C 와 수용체 C 가 4.0Å 이내인 원자쌍 수 |
| `receptor_clash_pairs` | 개 | 리간드-수용체 중원자쌍이 2.2Å 보다 가까운 수 (입체 충돌) |
| `salt_bridge_pairs` | 개 | 리간드 전하 원자와 반대 전하 수용체 원자가 4.0Å 이내인 쌍. 리간드 전하 미상이면 null |
| `aromatic_contact_pairs` | 개 | 리간드 방향족 원자와 수용체 방향족 잔기 원자가 4.5Å 이내인 쌍. 미상이면 null |

## cat3 — 표면·매몰 (11번, 7개)

| 이름 | 단위 | 정의 |
|---|---|---|
| `ligand_sasa_isolated_A2` | Å² | 수용체 없이 리간드 중원자만의 용매접근표면적 |
| `ligand_sasa_complex_A2` | Å² | 수용체와 함께일 때 리간드 중원자의 노출 SASA |
| `ligand_buried_sasa_A2` | Å² | isolated − complex. 결합으로 매몰된 리간드 표면적 |
| `ligand_buried_fraction` | 비율 | buried / isolated. isolated=0 이면 null |
| `ligand_sasa_isolated_polar_A2` | Å² | isolated SASA 중 N·O 원자 기여 |
| `ligand_sasa_isolated_nonpolar_A2` | Å² | isolated SASA 중 N·O 외 원자 기여 |
| `ligand_buried_polar_A2` | Å² | N·O 원자의 매몰 SASA |

**`ligand_sasa_complex_A2` 는 최종 7개에 들어갔습니다.**

## cat4 — 리간드 내부구조 (15번, 8개)

06번 원자 대응으로 템플릿 결합 그래프를 전사해 씁니다.

| 이름 | 단위 | 정의 |
|---|---|---|
| `lig_bond_count` | 개 | 템플릿 결합 수 |
| `lig_bond_len_min_A` / `_max_A` / `_mean_A` | Å | 관찰된 결합 길이 최소 / 최대 / 평균 |
| `lig_long_bonds` | 개 | 길이 > 1.9Å 인 결합 수 |
| `lig_short_bonds` | 개 | 길이 < 1.0Å 인 결합 수 |
| `lig_internal_clashes` | 개 | 결합 경로 4 이상 떨어졌는데 3D 거리 < 2.5Å 인 비결합 원자쌍 수 |
| `lig_min_nonbonded_dist_A` | Å | 결합 경로 4 이상 쌍의 최소 3D 거리. 그런 쌍이 없으면 null |

**`lig_bond_len_max_A` 는 최종 7개에 들어갔습니다.**

## cat5 — 포켓 적합성 (14번, 7개)

P2Rank(Java, CPU 전용) 를 돌립니다. 외부 바이너리라 19번 단일패스 통합에서 제외하고
14·22번으로 따로 둡니다.

| 이름 | 단위 | 정의 |
|---|---|---|
| `num_predicted_pockets` | 개 | P2Rank 가 예측한 포켓 수 (0 도 관찰로 기록) |
| `top_pocket_score` | 점수 | 순위 1 포켓의 P2Rank score. 포켓이 없으면 null |
| `top_pocket_probability` | 확률 | 순위 1 포켓의 확률 |
| `ligand_pocket_rank` | 순위 | 리간드 중심에 가장 가까운 포켓의 순위 (1 이면 최상위 포켓) |
| `ligand_pocket_score` / `_probability` | 점수 / 확률 | 그 포켓의 score / 확률 |
| `ligand_to_pocket_center_dist_A` | Å | 리간드 중심과 가장 가까운 포켓 중심 사이 거리 |

**`top_pocket_score` 는 최종 7개에 들어갔습니다.**

## cat6/7 — 물·금속 (13번, 8개)

| 이름 | 단위 | 정의 |
|---|---|---|
| `water_observed_count` | 개 | 예측 구조에서 관찰된 물 분자 수. **0 도 관찰된 사실로 기록** |
| `water_bridge_count` | 개 | 리간드와 수용체 모두와 수소결합 거리 내인 물 수. 물이 없으면 null (계산 불가) |
| `metal_observed_count` | 개 | 구조에서 관찰된 금속 원자 수 (0 포함) |
| `metal_in_ligand_count` / `metal_in_receptor_count` | 개 | 리간드 / 수용체 원자 집합에 포함된 금속 수 |
| `metal_independent_count` | 개 | 어느 쪽도 아닌 독립 금속 원자 수 |
| `min_metal_ligand_distance_A` | Å | 금속과 리간드 중원자 사이 최소 거리. 금속이 없으면 null |
| `metal_ligand_receptor_bridge` | 참/거짓 | 리간드와 수용체 모두를 배위 거리 내에 두는 금속 존재 여부 |

**`0` 과 `null` 을 구분합니다** — "없다고 관찰됨" 과 "계산할 수 없음" 은 다른 정보입니다.

## cat8 — 리간드 고유 (12번, 12개)

입력 SMILES 에서 RDKit 으로 계산합니다. **pose 와 무관하므로 시스템 안에서 상수**입니다
(40번 사다리의 `F7C` 칸이 이 상수들을 넣으면 달라지는지 직접 검증했습니다).

`lig_mol_weight` `lig_heavy_atoms` `lig_rotatable_bonds` `lig_hbd` `lig_hba` `lig_tpsa`
`lig_logp` `lig_ring_count` `lig_aromatic_rings` `lig_fraction_csp3` `lig_num_heteroatoms`
`lig_formal_charge`

## gnina docking score (27번, 3개)

`METRICS = ('affinity', 'cnn_score', 'cnn_affinity')` × 모드(`score_only`) 로 열 이름이
만들어집니다. 23번이 `score_only` vs `local_only` 변별력을 먼저 비교했습니다.

| 이름 | 주는 정보 |
|---|---|
| `affinity_score_only` | gnina 의 결합 친화도 추정 |
| `cnn_score_score_only` | gnina CNN 의 pose 점수 |
| `cnn_affinity_score_only` | gnina CNN 의 친화도 추정 |

**세 개 전부 최종 7개에 들어갔고, `affinity_score_only` 단독이 가장 강한 대조군입니다.**
추론 비용의 대부분이 여기입니다 (새 타깃 1개 · 8코어 · 100 pose 에 약 500초).

## 합의 — consensus (41번, 8개)

**현재 63개 feature 가 전부 pose 를 홀로 봅니다.** 같은 시스템의 다른 99개와 비교하는
feature 가 0개였고, 그게 이 계열을 먼저 만든 이유입니다. 사전 근거는 ConsDock(2002).

거리 정의에 세 가지를 반드시 처리합니다 — ① 쌍마다 수용체 CA 로 Kabsch 정렬(co-folding
출력은 pose 마다 수용체 좌표계가 다름) ② 06번 원자 대응으로 템플릿 SMILES 순서 맞춤
③ 템플릿 그래프 자기동형을 열거해 순열 중 최소 RMSD(리간드 84%가 대칭 다중도 2~72).

| 이름 | 단위 | 정의 |
|---|---|---|
| `cons_nn2_total` | 개 | 나와 리간드 RMSD < 2.0Å 인 다른 pose 수 (0~99) |
| `cons_nn2_other_gen` | 개 | 그중 다른 생성기에서 온 pose 수 |
| `cons_gen_agree_2A` | 개 | 나와 2.0Å 이내 pose 를 하나라도 가진 다른 생성기 수 (0~3) |
| `cons_nn1_total` | 개 | 나와 리간드 RMSD < 1.0Å 인 다른 pose 수 |
| `cons_nearest_dist` | Å | 가장 가까운 다른 pose 까지의 리간드 RMSD |
| `cons_medoid_dist` | Å | 시스템 메도이드(거리 합 최소 pose)까지의 리간드 RMSD |
| `cons_mean_dist` | Å | 다른 99개 pose 까지의 평균 리간드 RMSD |
| `cons_cluster_rank_2A` | 순위 | 그리디 2.0Å 군집 후 내 군집의 크기 순위 (1 = 가장 큰 군집) |

**진단 열**(feature 아님): `cons_ca_rmsd_mean` `cons_n_atoms` `cons_automorphisms`
`cons_automorphisms_truncated` `cons_mapping_reused`

## 타당성 — validity (42번, 8개)

| 이름 | 단위 | 정의 |
|---|---|---|
| `val_angle_dev_rms` | 비율 | 위상 거리 2 인 원자쌍(결합각)의 상대 이탈 RMS |
| `val_aromatic_flat_max` | Å | 방향족 고리의 최소제곱 평면에서 원자 이탈 최대값. 고리 없으면 null |
| `val_double_bond_flat_max` | Å | sp2–sp2 비고리 이중결합의 평면성 이탈 (S·P·Se·As·Te 중심 제외) |
| `val_stereo_mismatch` | 개 | 템플릿의 키랄 중심(R/S)·이중결합(E/Z) 중 3D 에서 다르게 나온 수 |
| `val_nonbond_min_ratio` | 비율 | 위상 거리 ≥ 3 쌍의 `d / 거리기하 하한` 최소값. 1 미만이면 분자 내 충돌 |
| `val_vdw_overlap_frac` | 비율 | 단백질 중원자와 거리 < 0.8×(vdW 반경 합) 인 리간드 중원자 비율 |
| `val_torsion_energy` | kcal/mol | MMFF94 비틀림 항만 켠 에너지 |
| `val_strain_energy` | kcal/mol | E(pose, 수소만 완화) − E(자유 완화). 리간드 변형 에너지 |

**46번이 이 계열을 PoseBusters 와 표본에서 대조합니다** — 직접 구현이 표준 도구보다
못해 신호를 놓친 것인지 가리기 위해서입니다.

## 상호작용 기하 (43번, 8개)

| 이름 | 단위 | 정의 |
|---|---|---|
| `int_hbond_count` | 개 | 공여체–받개 중원자 거리 ≤ 3.5Å 이고 각도 조건(≥ 130°)을 만족한 수 |
| `int_hbond_best_angle` | ° | 만족한 수소결합 중 최대 각도. 없으면 null |
| `int_pi_stack_count` | 개 | 방향족 고리 쌍 중심 거리 ≤ 5.5Å + 평면 각도·오프셋 조건 만족 수 |
| `int_pi_stack_min_dist` | Å | 만족한 쌓임 중 최소 중심 거리. 없으면 null |
| `int_cation_pi_count` | 개 | 양이온–고리 중심 거리 ≤ 6.0Å, 법선 각도 ≤ 30°. 양방향 |
| `int_halogen_bond_count` | 개 | C–X(Cl·Br·I)···O/N/S ≤ 4.0Å 이고 C–X···A ≥ 140° |
| `int_metal_coord_count` | 개 | 금속과 거리 ≤ 2.8Å 인 리간드 N/O/S 수 |
| `int_buried_polar_unsat` | 개 | 매몰됐는데(4.5Å 안 단백질 중원자 ≥ 6) 3.5Å 안에 단백질 N/O 가 없는 리간드 N/O 수 |

**46번이 이 계열을 ProLIF 와 대조합니다.**

---

## 최종 모델이 쓰는 7개

```
affinity_score_only        gnina      (27)
cnn_affinity_score_only    gnina      (27)
cnn_score_score_only       gnina      (27)
lig_bond_len_max_A         cat4       (15)
ligand_sasa_complex_A2     cat3       (11)
pl_min_distance_A          cat1       (07)
top_pocket_score           cat5       (14)
```

**순서가 중요합니다.** xgboost 는 열 이름을 보지 않고 위치만 봅니다. 이 순서대로 행렬을
만들지 않으면 **오류 없이 틀린 점수**가 나옵니다. 정본은
`out/models/37_run_freeze_v2/feature_order.json` 입니다.

## 결측 처리

**`NaN` 을 그대로 넣습니다. 0 으로 채우면 안 됩니다.** 부스팅이 결측을 분기로 다루므로
0 으로 채우면 "값이 0" 과 "값을 모름" 이 섞입니다. `null` 이 나오는 조건은 각 feature
정의에 적혀 있습니다 (예: 포켓이 없으면 `top_pocket_score` 는 null).
