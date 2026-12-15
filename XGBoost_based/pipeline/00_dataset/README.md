# 00_dataset/ — 데이터를 세우고 믿을 수 있는지 확인한다

feature 를 만들기 **전에** 해야 하는 일들입니다. 어떤 pose 가 있는지 목록을 만들고, 그
구조 파일이 읽을 만한지 점검하고, 입력과 출력의 역할이 어떻게 대응되는지 근거를 남기고,
정답 라벨을 붙이고, 누수 없는 분할을 라벨 보기 전에 고정합니다.

**이 폴더의 산출물이 나머지 전부의 입력입니다.** 특히 05번의 역할 대응(`selected_atom_sets`)
은 feature 추출 전체가 읽고, 18번의 분할은 모든 학습·평가가 읽습니다.

## 순서

```
02 목록  ->  03 선정  ->  04 구조 점검  ->  05 역할 대응  ->  (01_feature_generation)
                                              |
                09 라벨 탐색 · 10 층화 · 24 라벨 표 · 18 분할
```

03·04·05 는 **단계 스크립트이면서 공통 함수 창고**였습니다. 지금은 공유 함수가 두 곳에
나가 있고, 원래 자리에는 같은 이름의 호환 별칭만 남아 있습니다.

- 입출력·구조 파일 읽기 → [`../common/`](../common/README.md)
- 입력 역할 판정(`inspect_input`·`get_observed`·`match_entities`) →
  [`../../src/inputs.py`](../../src/README.md)

그래서 06·08·20·21·22·27·41~47번은 05번을 부르지 않고 `src/inputs.py` 에서 바로
가져옵니다. 예전에는 05번을 통째로 불러야 했고, 05번은 다시 04 → 03 을 불렀습니다.

## 스크립트

| 번호 | 역할 | 출력 (`out/<여기>/`) | 러너 |
|---|---|---|---|
| **02** | 예측 구조의 식별자와 파일 경로를 연결하는 목록 작성 도구 | `pose_index/` | `02_run_pose_index_full.sh` · `02_run_pose_index_pilot.sh` |
| **03** | 입력 처리 검증에 쓸 다양한 시스템과 네 모델의 예시 pose 를 고른다 | `representative_systems/` | `03_run_select_representative_systems.sh` |
| **04** | 선정한 예측 CIF 의 입력 표현을 **읽기 전용으로** 점검한다 | `structure_audit/` | `04_run_audit_selected_structures.sh` |
| **05** | 전체 생성 입력과 선정된 출력 구조의 역할 대응 근거를 기록한다 | `input_roles/05_run_audit_input_roles/` | `05_run_audit_input_roles.sh` |
| **09** | 08번 접촉 feature 와 GT 라벨(`sc_rmsd`)의 관계를 탐색 분석한다 | `label_exploration/09_run_label_exploration/` | `09_run_label_exploration.sh` |
| **10** | 08번 접촉 feature 와 `sc_rmsd` 라벨을 난이도 층화로 한 차례 정리한다 | `label_stratified/10_run_label_stratified/` | `10_run_label_stratified.sh` |
| **18** | 누수 방지 데이터 분할(B②)을 **라벨을 보기 전에** 고정한다 | `data_split/18_run_make_split/` | `18_run_make_split.sh` |
| **24** | 전체 460k pose 의 `sc_rmsd` 정답 라벨 표를 만든다 | `labels/24_run_build_labels/` | `24_run_build_labels.sh` |

## 돌리는 법

```bash
sbatch pipeline/00_dataset/shell/05_run_audit_input_roles.sh
```

```bash
sbatch pipeline/00_dataset/shell/18_run_make_split.sh
```

## 알아둘 것

- **18번이 분할을 라벨 보기 전에 고정하는 것**이 이 프로젝트의 누수 방지 장치입니다.
  분할은 유사도 덩어리(클러스터) 단위이고, 학습·검증·실전이 같은 덩어리를 공유하지
  않습니다. 자세한 것은 `../04_validation/VALIDATION.md`.
- 04·05 는 **좌표와 식별자를 바꾸지 않습니다.** 점검과 기록만 합니다.
- 출력 폴더는 덮어쓰지 않습니다. 기존 폴더가 있으면 `FileExistsError` 로 멈춥니다.
  `--tag` 로 분리하세요.
