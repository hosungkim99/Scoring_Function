# 44번 통합 — 사전 작업 메모 (2026-11-10 저녁)

내일 "44번 써"로 바로 시작하기 위한 것. 26번 통합의 계약을 읽고 그대로 맞춘다.
`pipeline/01_feature_generation/44_integrate_v2.py` + `shell/44_run_integrate_v2.sh` 를 쓴다.

---

## 1. 26번이 하는 일 — 그대로 따를 계약

### 입력과 조인
```
기준 pose 집합   21번 combined_features_all.parquet  (460,300 행)
left join        22번 pocket, 27번 gnina, 24번 labels, 18번 split
키               KEYS = ['system_id', 'model', 'seed', 'sample']   (normalize_keys: str,str,int,int)
검사             각 입력의 키 집합이 기준과 일치하는지 (missing_in_source / extra_in_source)
                 중복 키 거부. 조인 후 행 수 == 기준 행 수
```

### 메타 vs feature 구분 (`load_source`)
```
META_COLUMNS    system_id model seed sample pose_id schema_version cif_sha256
                status skip_reasons_json error_message ligand_typing cat4_available ligand_mapping_status
META_PREFIXES   mode_status_
PREFIXED_META   status skip_reasons_json error_message schema_version cif_sha256
                -> 추출원 접두사를 붙여 보존 (combined_status, pocket_status, gnina_status …)
feature         위에 해당하지 않는 모든 열. 이름은 바꾸지 않는다
```

### 카탈로그
```
feature_catalog.csv   열: feature, category, non_null, null, coverage
                      CATEGORY_OF 에 있는 열만 들어간다. 없는 열은 uncatalogued 로 보고되고
                      status 가 CHECK_REQUIRED 가 된다
category_coverage.csv 군별 "전부 있는 pose" 수
status_breakdown.csv  *_status 열 값 분포
```

### 널 정책
```
feature 를 0 으로 채우지 않고 널 보존. 왜 비었는지는 접두사 status 열로 추적
```

### 출력
```
out/feature_matrix_all/26_run_integrate_all[_TAG]/
  unified_all.parquet  feature_catalog.csv  category_coverage.csv  status_breakdown.csv
  integration_report.json  RUN_COMPLETE.json
status = INTEGRATION_COMPLETE  iff  키 집합 일치 and 입력 미변경 and uncatalogued 없음
```

---

## 2. 하류(28~40번)가 행렬·카탈로그에 기대하는 것

```
경로        baseline.DEFAULT_MATRIX = out/feature_matrix_all/26_run_integrate_all_final
            -> 모든 하류가 --matrix 로 바꿀 수 있음. 44 출력 폴더를 넘기면 됨
파일        unified_all.parquet + feature_catalog.csv  (둘 다 필수)
메타 열     system_id model seed sample pose_id sc_rmsd near_native label_known split cv_fold
            (38·39·40 이 이 10개를 읽는다. pocket_cluster is_diagnostic 도 있으면 씀)
pose_id     'system|model|seed|sample'  (41~43 도 같은 형식)
feature 선택 baseline.select_features(frame, catalog, exclude_categories=set())
            카탈로그 행을 순회하며: 열 없음 / 비수치 / 전부 널 / 전역 상수(nunique<=1) 제외
            -> 카탈로그에 있는 것 = 후보. **카탈로그에서 빼면 하류가 못 본다**
```
따라서 44 에서 "후보에서 제외"는 **카탈로그에서 빼는 것**으로 구현하면 하류 코드를 안 고친다.

---

## 3. 41·42·43 출력의 열 구조

| 추출 | parquet | feature 8개 | 진단(메타로 분류) |
|---|---|---|---|
| 41 | `out/consensus/41_run_consensus_full/consensus_features.parquet` | `cons_nn2_total cons_nn2_other_gen cons_gen_agree_2A cons_nn1_total cons_nearest_dist cons_medoid_dist cons_mean_dist cons_cluster_rank_2A` | `pose_index cons_ca_rmsd_mean cons_n_atoms cons_automorphisms cons_automorphisms_truncated cons_mapping_reused` |
| 42 | `out/validity/42_run_validity_full/validity_features.parquet` | `val_angle_dev_rms val_aromatic_flat_max val_double_bond_flat_max val_stereo_mismatch val_nonbond_min_ratio val_vdw_overlap_frac val_torsion_energy val_strain_energy` | `val_bond_viol_frac val_angle_viol_frac val_nonbond_lower_viol_frac val_energy_pose val_energy_relaxed val_mmff_ok val_n_aromatic_rings val_n_double_bonds val_n_chiral_centers val_aromatic_flat_viol val_stereo_mismatch_raw val_mapping_reused` |
| 43 | `out/interaction_geom/43_run_interaction_full/interaction_features.parquet` | `int_hbond_count int_hbond_best_angle int_pi_stack_count int_pi_stack_min_dist int_cation_pi_count int_halogen_bond_count int_metal_coord_count int_buried_polar_unsat` | `int_lig_donors int_lig_acceptors int_lig_arom_rings int_lig_cations int_lig_halogens int_lig_polar int_prot_arom_rings_8A int_metals_6A int_hbond_lig_donor_count int_hbond_lig_acceptor_count int_mapping_reused` |

공통 메타: `pose_id schema_version status skip_reasons_json error_message` (cif_sha256 없음).
세 파일 모두 460,300 행, 키 집합 = 기준과 동일(병합 보고서 completeness_ok=true).
skip 9,899 pose 는 세 파일에서 같은 집합 (21번과 같은 사유).

**26번 `load_source` 를 그대로 쓰면 진단 열이 feature 로 들어간다.** 44 는 진단 열 목록을 META 에 추가해야 한다.

---

## 4. 44번 설계

### 입력
```
--base      26번 최종 행렬 unified_all.parquet  (기준 pose 집합 + 기존 63 feature + 라벨 + 분할)
            -> 21·22·27·24·18 을 다시 조인하지 않는다. 26 결과를 기준으로 삼는다
--consensus --validity --interaction   41·42·43 병합 parquet
--tag
```

### 새 카테고리
```
cat9_consensus      8    cat10_validity      8    cat11_interaction   8
```

### 변환 (사전 등록)
```
val_strain_energy_log1p = log1p(max(0, val_strain_energy))     <- 카탈로그에 이걸 넣고 원본은 메타
val_torsion_energy      그대로 (음수 가능, 꼬리 없음)
나머지                  원본값
```

### 검사 둘 — 이번 사이클의 재발 방지 장치. **기존 63개에도 처음 적용**
```
① 시스템 내 상수   feature 마다 "시스템 안에서 고유값 1개인 시스템 비율"
                   >= CONSTANT_SHARE(0.99) 이면 후보 제외  (리간드 기술자 15개가 여기서 빠진다)
② 생성기 꼬리표    시스템 안 분산 중 생성기 간 분산이 차지하는 비율(η²)을 시스템별로 내고 평균
                   >= GEN_LABEL_SHARE(0.95) 이면 후보 제외  (pose 를 가르는 게 아니라 생성기를 가름)
                   -> 셋 중 걸리는 게 있는지 보는 것이 목적. 없을 수도 있다
③ 전역 상수·전부 널  26 과 같음 (select_features 가 또 거른다)
```

### 카탈로그 둘
```
feature_catalog.csv        후보만 (검사 통과). 하류 호환
feature_catalog_full.csv   전부 + 열: candidate(bool) exclude_reason constant_share generator_eta2
```

### 출력
```
out/feature_matrix_all/44_run_integrate_v2[_TAG]/
  unified_all.parquet          기존 열 전부 + 새 24 feature + 변환 1 + 새 진단(메타)
  feature_catalog.csv  feature_catalog_full.csv  category_coverage.csv  status_breakdown.csv
  integration_report.json  RUN_COMPLETE.json
```

### 자기 점검
```
행 수 460,300, 키 중복 0, 세 입력 키 집합 == 기준
기존 63 feature 값이 26 결과와 바이트 동일 (열 비교)
상수 검사가 lig_* 15개를 정확히 잡는가 (이름 목록 고정해 대조)
새 24개 중 상수 검사 통과 수 보고 (할로겐·금속은 걸릴 수 있음 — 그게 정상)
uncatalogued 없음
```

### 예상 후보 수
```
기존 63 − 상수 15 − 전역상수·널(select_features) 6 ≈ 42
신규 24 − (할로겐·금속 등 걸리는 것) ≈ 20~22
합계 약 62~64  (내일 실측)
```

---

## 5. 결정해 둘 상수 (사전 등록)
```
CONSTANT_SHARE   = 0.99
GEN_LABEL_SHARE  = 0.95
STRAIN_TRANSFORM = log1p(max(0,x))
```

## 6. 내일 순서
```
① 43 병합 → 결과 확인 (특히 수소결합 공여체/받개 분해, 할로겐·금속 0 아님 비율)
② 44 작성 (이 메모대로) → 로컬 검증: 26 최종 행렬 + 41·42 로컬 사본으로 실제 실행 가능
   (43 은 서버에만 있으므로 로컬은 두 계열로, 서버에서 셋)
③ 서버 실행 (분 단위) → 후보 수·검사 결과
④ 45 재선별 설계 시작
```

## 7. 미결 (44 와 무관하나 잊지 말 것)
```
기록 갱신       11-09·10 이틀치 전부 미기록 (HANDOFF §0·§2·§3·§5·§6, 개발일지 §10.21·§11.19)
42 오류 1건     코드는 고쳤고 재실행 안 함 (1/450,400)
41 자기동형 잘림 2,100 pose (21 시스템) — 거리 과대평가 가능. 기록만
선택 규칙       2Å 하드 제약은 45·46 뒤에 굳힌 점수 위에서 따로 (pairwise_rmsd.parquet 사용)
```
