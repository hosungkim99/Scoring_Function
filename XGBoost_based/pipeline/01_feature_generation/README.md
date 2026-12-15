# 01_feature_generation/ — pose 하나하나에서 숫자를 뽑는다

GT 를 쓰지 않고 pose 에서 계산할 수 있는 것만 뽑습니다. 23개 스크립트가 있고, 크게
**파일럿 → category별 추출 → 단일패스 통합 → 샤드 전체 실행 → 통합 행렬** 순서입니다.

feature 이름·정의·주는 정보는 [FEATURES.md](FEATURES.md) 에 모아 두었습니다.

## 순서

```
01 파일럿(접촉만)
          07 접촉 · 11 표면 · 12 리간드 · 13 물·금속 · 15 내부구조 · 16 상호작용
                      |                              14 포켓(P2Rank, 외부 바이너리라 따로)
                      v
          19 단일패스 통합 (CIF 를 pose당 1회만 읽는다)
                      v
          20 자립형 엔진 -> 21 전체 샤드 · 22 포켓 샤드 · 27 gnina 샤드
                      v
          26 통합 행렬 + 라벨
                      v
          41 합의 · 42 타당성 · 43 상호작용   ->  44 통합 행렬 v2
                                                  46 표준 도구 대조
```

**19번이 이 폴더의 설계 전환점입니다.** category 마다 CIF 를 따로 읽던 것을 pose 당 한 번만
읽도록 합치면서, 기존 per-category 스크립트의 **핵심 함수를 그대로 재사용**하고 값이
달라지지 않았는지 전수 대조합니다(self-validation).

## 스크립트

### 파일럿·category별 추출

| 번호 | 역할 | 출력 (`out/<여기>/`) | 러너 |
|---|---|---|---|
| **01** | pose 4개만 쓰는 파일럿(category 1). 설치·GT·공유 환경 변경을 하지 않는다 | `pilot_contacts/<run_id>/` | 없음 (직접 실행) |
| **06** | 깨끗한 단일 유기 비폴리머 리간드에 한정해 입력 SMILES 그래프와 출력 원자의 대응을 기록 | `ligand_mapping/06_run_map_ligand_atoms/` | `06_run_map_ligand_atoms.sh` |
| **07** | 단백질-리간드 접촉·거리 feature (category 1) | `contact_features/07_run_contact_features/` | `07_run_contact_features.sh` |
| **08** | 선정 40시스템의 전체 100 pose(약 4,000개)로 접촉 feature 확대 추출 | `contact_features_expanded/.../` | `08_run_contact_features_expanded.sh` |
| **11** | 리간드 표면적·매몰 (category 3) | `surface_features/.../` | `11_run_surface_features.sh` |
| **12** | 리간드 고유 특성 (category 8). 입력 SMILES 에서 | `ligand_descriptors/.../` | `12_run_ligand_descriptors.sh` |
| **13** | 물 매개 (category 6) 와 금속 관련 (category 7) | `water_metal_features/.../` | `13_run_water_metal_features.sh` |
| **14** | 예측 포켓 적합성 (category 5). P2Rank | `pocket_features/.../` | `14_run_pocket_features.sh` |
| **15** | 리간드 내부 구조 타당성 (category 4). 06번 원자 대응으로 | `ligand_geometry/.../` | `15_run_ligand_geometry.sh` |
| **16** | 단백질-리간드 상호작용·반발 (category 2) | `interaction_features/.../` | `16_run_interaction_features.sh` |
| **17** | 8개 후보군의 표본 feature 표를 `pose_id` 로 통합 | `feature_matrix/.../` | `17_run_integrate_features.sh` |

### 단일패스 통합과 전체 실행

| 번호 | 역할 | 출력 | 러너 |
|---|---|---|---|
| **19** | 통합 단일패스 추출기(A6a). CIF 를 pose당 1회만 읽고 cat1·2·3·4·6/7·8 을 전부 계산. 기존 per-category 산출물과 전 값 대조 | `combined_features/.../` | `19_run_combined_extractor.sh` |
| **20** | 자립형 통합 추출기(A6b·A6c 엔진). 저장된 대응 없이 pose 마다 역할·원자 대응을 직접 계산 | `combined_full/.../` | `20_run_combined_extractor_full.sh` |
| **21** | 전체 460k pose 통합 추출(A6c). 시스템을 샤드로 나눠 병렬·재개·병합 | `combined_all/.../` | `21_run_shard.sh` → `21_run_merge.sh` |
| **22** | 전체 포켓 적합성(category 5) 추출(A6c-2). P2Rank 샤드 | `pocket_all/.../` | `22_run_pocket_shard.sh` → `22_run_pocket_merge.sh` |
| **23** | gnina docking score smoke test. `score_only` vs `local_only` 변별력 비교 | `gnina_smoke/.../` | `23_run_gnina_smoke.sh` · `23_run_gnina_smoke_cpu.sh` |
| **27** | gnina docking score 전체 추출(③). 샤드·pose 단위 재개·병합 | `gnina_all/` | `27_run_gnina_shard.sh` → `27_run_gnina_merge.sh` |
| **26** | 전체 460k pose 의 feature 를 하나로 통합하고 `sc_rmsd` 라벨을 붙인다 | `feature_matrix_all/` | `26_run_integrate_all.sh` |

### 추가 feature 세 계열 (다음 사이클)

| 번호 | 역할 | 출력 | 러너 |
|---|---|---|---|
| **41** | pose 끼리의 **합의**(consensus). 시스템 안 100 pose 의 쌍별 거리 | `consensus/` | `41_run_consensus_shard.sh` → `41_run_consensus_merge.sh` |
| **42** | 물리적 **타당성**. 리간드 pose 가 화학적으로 멀쩡한가 | `validity/` | `42_run_validity_shard.sh` → `42_run_validity_merge.sh` |
| **43** | **상호작용**의 종류와 기하. "무엇이 어떤 각도로 닿나" | `interaction_geom/` | `43_run_interaction_shard.sh` → `43_run_interaction_merge.sh` |
| **44** | 통합 행렬 v2 — 26번 최종 행렬에 41·42·43 을 붙인다. 설계 메모: [`44_PREP.md`](44_PREP.md) | `feature_matrix_all/` | `44_run_integrate_v2.sh` |
| **46** | 표준 도구 대조. 42·43 의 직접 구현을 PoseBusters·ProLIF 와 표본에서 비교 | `toolcheck/` | `46_run_toolcheck.sh` |
| **47** | **학습된** pose 평가 점수. GenScore 를 zero-shot 으로 돌려 점수를 뽑고 co-folding 신뢰도를 함께 묶는다. 사람이 고른 feature 대신 모델이 배운 점수를 쓸 수 있나 | `learned_scores/` | `47_run_learned_shard.sh` → `47_run_learned_merge.sh` |

## 돌리는 법

샤드는 배열 작업으로 먼저 돌리고 병합을 뒤에 돌립니다.

```bash
sbatch --array=0-4 pipeline/01_feature_generation/shell/41_run_consensus_shard.sh --num-shards 5 --tag full
```

```bash
sbatch pipeline/01_feature_generation/shell/41_run_consensus_merge.sh --tag full
```

## 알아둘 것

- **GT 를 쓰지 않습니다.** `sc_rmsd`·라벨을 읽지 않고 test 를 열지 않습니다. 추출은 라벨과
  무관하므로 4,603 시스템 전부를 처리합니다.
- **category 5(포켓) 는 외부 바이너리(P2Rank, Java)라 통합에서 빼고** 14·22번으로 따로
  둡니다. 19번 docstring 에 그 이유가 있습니다.
- **gnina 는 GPU 를 쓰지 않습니다.** 쓰려다 못 썼고(48시간 포화) CPU 결과와 완전히
  일치해서 문제가 되지 않았습니다. `GNINA_CMD` 로 덮어쓰면 GPU 경로가 열립니다.
- **비용은 전부 feature 추출이고 그중 gnina 가 가장 큽니다.** 모델은 공짜입니다.
- 41번의 비용 지렛대는 **매핑 재사용**입니다 — 생성기당 첫 pose 만 매핑하고 나머지는
  리간드 원자 이름이 같은지 확인한 뒤 이름으로 대응을 재사용합니다.
