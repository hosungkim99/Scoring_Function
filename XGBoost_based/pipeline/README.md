# pipeline/ — GT-free scoring function 파이프라인

co-folding 으로 만든 pose 100개 중에서 **정답을 모르는 상태로** 정답에 가까운 것을 Top-k 로
고르는 일을 합니다. 스크립트 48개와 러너 58개가 번호 01~47 과 99 로 붙어 있습니다.

**번호는 기록이 인용하는 식별자입니다.** 개발일지·HANDOFF·보고서가 "38번이 확정한 것"
같은 식으로 번호를 가리키므로 번호는 바뀌지 않습니다. 바뀌는 것은 폴더뿐입니다.

## 폴더

| 폴더 | 하는 일 | 번호 |
|---|---|---|
| [`common/`](common/README.md) | 경로 등록표와 공통 함수. **파이프라인 스크립트를 부르지 않는다** | — |
| [`../src/`](../src/README.md) | 여러 단계가 함께 쓰는 로직. 번호 스크립트가 서로를 라이브러리로 부르지 않게 하려고 2026-12 에 떼어냈다 | — |
| [`00_dataset/`](00_dataset/README.md) | 데이터를 세우고 믿을 수 있는지 확인 | 02 03 04 05 09 10 18 24 |
| [`01_feature_generation/`](01_feature_generation/README.md) | pose 하나하나에서 숫자를 뽑는다 | 01 06 07 08 11~17 19~23 26 27 41~44 46 47 |
| [`02_feature_selection/`](02_feature_selection/README.md) | 몇 개가 실제로 필요한가 | 32 33 34 36 45 |
| [`03_train/`](03_train/README.md) | 학습기를 만들고 굳힌다 | 28 29 30 31 37 40 |
| [`04_validation/`](04_validation/README.md) | 공통 규칙으로 채점하고 왜 틀리는지 가린다 | 25 38 |
| [`05_test/`](05_test/README.md) | 봉인한 test 를 연다 | 35 |
| [`06_handout/`](06_handout/README.md) | 남에게 건네는 것 (스크립트 없음) | — |
| [`07_benchmark/`](07_benchmark/README.md) | 기존 점수 하나보다 나은가 | 39 |
| [`99_tools/`](99_tools/README.md) | 파이프라인 단계가 아닌 도구 | 99 |

**각 단계 폴더 안의 `shell/` 에 러너(`.sh`)가 모여 있습니다.** `.py` 는 단계 폴더에,
그것을 `sbatch` 로 거는 `NN_run_*.sh` 는 그 아래 `shell/` 에 둡니다. `GNN_based/pipeline`
과 같은 모양입니다.

```
01_feature_generation/
├── 07_contact_features.py          <- 계산하는 쪽
├── README.md
└── shell/
    └── 07_run_contact_features.sh  <- 제출하는 쪽
```

러너는 **제출한 디렉터리가 곧 작업 디렉터리**라고 가정하므로, `shell/` 안으로 들어가지
말고 언제나 `XGBoost_based/` 에서 제출합니다.

## 번호 스크립트가 서로를 부르지 않는다

예전에는 뒤 번호가 앞 번호를 통째로 불러 그 안의 함수를 썼습니다. 그래서 45번을 돌리면
다른 스크립트 15개가 함께 실행됐고, 40번을 읽으려면 28번부터 읽어야 했습니다.

```
전  45 -> 40 -> 39 -> 38 -> 36 -> 35 -> 34 -> 33 -> 32 -> 31 -> 30 -> 29 -> 28 -> 05 -> 04 -> 03
후  45 -> 40 -> 39 -> 38 -> 36 -> 35          (48개 평균 1.4개 · 22개는 아무것도 안 부른다)
```

공유되던 부분은 [`../src/`](../src/README.md) 로 옮겼습니다. 남은 연결은 **진짜 단계 간
의존**입니다 — 38번은 36번의 `rankdata` 를, 39번은 38번의 `load_freeze_reference` 를,
45번은 40번의 `oof_scores` 를 씁니다.

새 스크립트는 앞 번호가 아니라 `common/` 과 `src/` 에서 가져옵니다.

```python
_io = _paths.load_common('io')
_matrix = _paths.load_src('matrix')
KEYS = _matrix.KEYS
```

## 문서

| 문서 | 내용 |
|---|---|
| [`01_feature_generation/FEATURES.md`](01_feature_generation/FEATURES.md) | feature 97개의 이름·정의·주는 정보 |
| [`03_train/TRAIN_SETTINGS.md`](03_train/TRAIN_SETTINGS.md) | 목적함수·등급·트리·시드·단조와 근거 |
| [`04_validation/VALIDATION.md`](04_validation/VALIDATION.md) | dev OOF·클러스터 폴드·k·경계·대조군 |
| [`06_handout/README.md`](06_handout/README.md) | 굳힌 모델을 받은 사람이 쓰는 법 |
| [`99_tools/REGRESSION.md`](99_tools/REGRESSION.md) | 정리가 로직을 바꾸지 않았음의 증명 |
| [`99_tools/DEPLOY.md`](99_tools/DEPLOY.md) | 서버 반영 절차와 숫자 회귀 (Phase 5) |
| [`02_feature_selection/SELECTION_RULES.md`](02_feature_selection/SELECTION_RULES.md) | 선별 방법·기준과 **고친 결함 4개** (45번 결과는 서버 뒤) |
| `07_benchmark/BENCHMARK.md` | **미작성** — 서버에서 39번 결과를 받은 뒤 |

## 전체 흐름

```
00_dataset           02 목록 -> 03 선정 -> 04 구조 점검 -> 05 역할 대응
                                    + 24 라벨 · 18 분할(라벨 보기 전 고정)
                                              |
01_feature_generation  category별 추출 -> 19 단일패스 -> 21/22/27 샤드 -> 26 통합 행렬
                                              |          41/42/43 추가 -> 44 v2 · 46 대조 · 47 학습된 점수
                                              v
02_feature_selection   32 사다리 -> 33 조합 -> 34 최종 집합 -> 36 분포 · 45 재선별
                                              v
03_train               28 -> 29 -> 30 -> 31  ->  37 굳히기  ->  40 사다리
                                              v
05_test                35 test 923 1회
                                              v
07_benchmark           39 단독 대조군과 짝지은 비교
                                              v
06_handout             model.json · predict.py · 사용법
04_validation          25 채점 하네스 · 38 진단  (위 전 과정이 쓴다)
```

## 코드 규칙

```
1 패치에 이스케이프 문자 금지
    \n 이 셸 계층에서 실제 줄바꿈으로 바뀌어 문자열 3곳이 깨진 적이 있다(32번).
    줄바꿈이 필요하면 빈 print() 를 따로 쓴다.

2 공유 코드는 common/ 과 src/ 에서 가져온다
    같은 계산을 두 번 구현하지 않는다 — 두 구현이 갈라지는 사고를 막는다. 두 번
    구현해야 하면 (예: predict.py 의 규칙 A) 반드시 전수 대조한다.
    예전에는 뒤 번호가 앞 번호를 importlib 로 불러 재사용했으나, 그 탓에 사슬이
    15단계까지 길어졌다. 지금은 공유분이 common/ 과 ../src/ 에 있다.

3 사전 등록
    판정 문턱과 "무엇을 고르지 않는다" 를 실행 전에 코드 상수로 박고 보고서에 찍는다.

4 자체 검증을 스크립트에 넣는다
    입력 해시 확인, 앞 단계 수치 재현, 저장-재적재 대조, 가드가 실제로 작동하는지.
    실패하면 STATUS=CHECK_REQUIRED, 종료코드 2.

5 출력 폴더는 덮어쓰지 않는다
    --tag 로 분리. 기존 폴더가 있으면 FileExistsError.

6 test 를 설계 결정에 쓰지 않는다
    dev 에서 확정하고 test 는 마지막 1회.

7 주석·docstring·문서는 한국어
```

## 경로를 어떻게 찾나

스크립트들은 서로를 `importlib` 로 불러 함수를 재사용합니다. 위치는 **`common/paths.py` 의
`REGISTRY` 한 곳**에만 적혀 있고, 각 스크립트는 `_paths.locate('05_audit_input_roles.py')`
로 묻습니다. 부트스트랩이 `common/paths.py` 를 **위로 올라가며** 찾기 때문에 폴더 깊이가
바뀌어도 스크립트를 고치지 않습니다.

러너의 `script_path` 와 의존 목록은 `99_tools/sync_runners.py` 가 그 표에서 생성합니다 —
손으로 고치지 않습니다.

**새 스크립트를 넣는 절차**는 [`common/README.md`](common/README.md) 에 있습니다.

## 돌리는 법

전부 `sbatch` 로만 제출합니다. 로그인 노드에서 직접 실행하거나 `nohup` 을 쓰지 않습니다.

```bash
sbatch pipeline/03_train/shell/40_run_ladder.sh --tag first
```

**`--mem` 을 절대 지정하지 않습니다** — 이 클러스터의 Slurm 이 각 노드에 1MB RAM 이
있다고 믿고 있어서 거부됩니다.

## 서버 작업 경계

```
쓰기 허용 루트   <작업 루트>
                 프로젝트: .../Scoring_Function, 하위 pipeline/ · logs/ · out/
원본 구조·평가 자료는 읽기 전용
기존 결과 덮어쓰기·삭제 금지   <- 스크립트가 FileExistsError 로 강제한다
출력 폴더 규칙   out/<작업종류>/<shell 스크립트 이름(확장자 제외)>/
                 모델을 만드는 스크립트의 <작업종류> 는 models 로 통일했다
```
