# XGBoost_based/ — 특징을 뽑아 트리로 학습하는 계열

이 저장소의 **세 계열 중 성적이 가장 좋은 쪽**입니다.  
포즈 하나하나에서 숫자(feature) 97개를 뽑고, 그 숫자로 경사 부스팅 트리를 학습합니다.

처음 오셨다면 [최상위 README](../README.md) 에서 문제 설명을 먼저 읽으시길 권합니다.

---

## 1. 이 폴더가 하는 일

표적 하나에 포즈가 100개 있습니다. 정답은 모릅니다.  
그중 정답에 가까운 것을 위로 올리는 **점수 함수**를 만드는 것이 목표입니다.

```
포즈 100개  ──▶  feature 97개씩 추출  ──▶  XGBoost 로 점수  ──▶  줄 세워 상위 k개
```

성적은 성공률 **0.8025** 입니다 (상위 1개가 정답과 2 Å 이내일 비율, 표적 4,603개).  
흔히 쓰는 기준선(후보가 가장 많이 모인 자리를 고르는 방법)이 0.7482 이므로 **+0.054** 입니다.

### "3세대" 라고 부르는 이유

이 계열은 세 번 다시 지어졌습니다. 앞의 둘도 지우지 않고 남겨 뒀습니다 —  
과거 숫자를 재현해 봐야 "이번 변경이 정말 도움이 됐나"를 말할 수 있기 때문입니다.

| 세대 | 지금 어디 | 무엇이었나 |
|---|---|---|
| 1세대 | [`../Linear_based/legacy_1st_gen/`](../Linear_based/) | 선형 모델만. **동결** |
| 2세대 | [`../shared/pipeline/`](../shared/) | 선형 + XGBoost 를 한 파일에서 |
| **3세대** | **이 폴더** | 단계를 번호로 쪼갠 본체 |

---

## 2. feature 97개 — 무엇을 보고 판단하나

사람이 설계한 숫자들입니다. 크게 세 묶음입니다.

| 묶음 | 무엇을 재나 | 직관 |
|---|---|---|
| **consensus** | 후보 100개가 서로 얼마나 모여 있는가 | 여러 방법이 같은 자리를 짚으면 그 자리가 맞을 가능성이 높다 |
| **confidence** | co-folding 프로그램이 스스로 매긴 자신감 점수 | 프로그램이 확신한 것을 믿어 본다 |
| **structure** | 포즈 자체의 기하학 — 충돌, 묻힘 정도, 접촉면 | 원자가 겹치거나 허공에 뜬 포즈는 틀렸을 가능성이 높다 |

**어느 묶음이 성능을 지고 있나** — 같은 Ridge 로 입력만 바꿔 재 봤습니다.

| 쓴 묶음 | 성공률 |
|---|---|
| 전부 | 0.792 |
| consensus 만 | 0.783 |
| structure 만 | 0.779 |
| confidence 만 | 0.772 |
| confidence + structure (consensus 제외) | 0.771 |

**consensus 가 혼자서 거의 다 합니다.** 셋을 합쳐야 가장 좋지만 폭은 크지 않습니다.  
feature 하나하나의 정의는 [`pipeline/01_feature_generation/FEATURES.md`](pipeline/01_feature_generation/FEATURES.md) 에 있습니다.

---

## 3. 폴더 구조

```
XGBoost_based/
├── pipeline/     번호 붙은 단계 스크립트 48개 + 러너 58개 + 공통 모듈 4개
│                러너(.sh)는 각 단계 폴더의 shell/ 안에 모여 있습니다
├── src/          여러 단계가 함께 쓰는 코드 — 입력 역할·행렬 규약·등급 규칙·학습
├── configs/      설정
├── guide/        입력 역할 설명서
├── out/          단계별 산출물 — 실행마다 폴더가 따로 생긴다
├── logs/         Slurm 로그
└── envs/         외부 점수 함수(GenScore) — 비교 대상으로만 쓴다
```

`pipeline/` 안은 다시 단계별로 나뉩니다. **자세한 지도는 [`pipeline/README.md`](pipeline/README.md) 에 있습니다.**

`guide/` 에는 [`05_input_roles_guide.md`](guide/05_input_roles_guide.md) 가 있습니다 —
**입력 구조에서 무엇이 단백질이고 무엇이 리간드인지 가려내는 규칙**을 적어 둔 설명서입니다.
5번 단계가 이 규칙대로 판정하므로, 판정이 이상해 보일 때 먼저 읽을 문서입니다.

| 단계 | 하는 일 |
|---|---|
| `00_dataset/` | 데이터를 세우고 믿을 수 있는지 확인 · 분할 고정 |
| `01_feature_generation/` | 포즈마다 숫자를 뽑는다 (가장 큰 단계) |
| `02_feature_selection/` | 97개 중 몇 개가 실제로 필요한가 |
| `03_train/` | 학습기를 만들고 굳힌다 |
| `04_validation/` | 공통 규칙으로 채점하고 왜 틀리는지 가린다 |
| `05_test/` | 봉인한 test 를 **딱 한 번** 연다 |
| `06_handout/` | 남에게 건네는 것 (모델 + 사용법) |
| `07_benchmark/` | 기존 점수 하나보다 나은가 |
| `99_tools/` | 파이프라인 단계가 아닌 도구 |

---

## 4. 번호가 붙어 있는 이유

스크립트 이름이 `18_make_split.py` 처럼 **번호로 시작**합니다.  
번호는 폴더와 무관하게 이어지고, 한 번 붙으면 바뀌지 않습니다.

개발 기록과 보고서가 *"38번이 확정한 것"* 처럼 번호로 인용하기 때문입니다.  
폴더는 바뀌어도 번호는 그대로 둡니다. 그래야 옛 기록이 계속 가리킬 수 있습니다.

그래서 번호가 폴더 안에서 연속이지 않습니다 — 이건 실수가 아니라 의도입니다.

---

## 5. 스크립트끼리 서로를 어떻게 찾나

뒤 번호가 앞 번호의 함수를 그대로 불러 씁니다. 같은 계산을 두 번 구현하지 않기 위해서입니다 —  
두 구현이 조금씩 갈라지면 어느 쪽이 맞는지 알 수 없게 됩니다.

위치는 **`pipeline/common/paths.py` 의 등록표 한 곳**에만 적습니다.  
각 스크립트는 파일 경로가 아니라 이름으로 묻습니다.

```python
_paths.locate('05_audit_input_roles.py')
```

이렇게 해 두면 폴더를 옮겨도 스크립트를 고칠 일이 없습니다.  
러너(`.sh`)의 경로도 손으로 쓰지 않고 `99_tools/sync_runners.py` 가 그 표에서 만들어 냅니다.

새 스크립트를 넣는 절차는 [`pipeline/common/README.md`](pipeline/common/README.md) 에 있습니다.

---

## 6. 돌리는 법

전부 **Slurm**(`sbatch`)으로 제출합니다. 공용 서버라 로그인 노드에서 직접 돌리지 않습니다.

> **처음 한 번.** 저장소 루트에서 `bash setup.sh` 를 돌려 로그 폴더를 만들고
> `paths.env` 를 채웁니다(저장소 바깥을 가리키는 경로). 자세한 것은
> [루트 README](../README.md#4-어떻게-돌리나) 를 보세요.
>
> **러너는 이 폴더에서 제출합니다.** 제출한 폴더가 곧 작업 폴더가 되고 `logs/` 도
> 그 기준입니다 — `#SBATCH` 줄에서는 쉘 변수가 확장되지 않아 절대경로를 쓸 수 없습니다.

```bash
cd XGBoost_based
sbatch pipeline/03_train/shell/40_run_ladder.sh --tag first
```

- 산출물은 `out/<작업 종류>/<러너 이름>/` 에 쌓입니다  
- **기존 폴더가 있으면 스크립트가 멈춥니다** — 덮어쓰기로 과거 결과를 잃지 않기 위해서입니다. 다시 돌리려면 `--tag` 로 이름을 달리합니다  
- 이 클러스터에서는 `--mem` 을 지정하면 거부됩니다

---

## 7. 지켜 온 규칙

숫자를 믿을 수 있게 만드는 장치들입니다. 하나씩 이유가 있습니다.

| 규칙 | 왜 |
|---|---|
| **test 를 설계에 쓰지 않는다** | 모든 결정은 dev 에서. test 는 마지막 한 번. 안 그러면 성적이 부풀려진다 |
| **분할을 라벨 보기 전에 고정한다** | 결과를 보고 가르면 유리하게 가르게 된다 |
| **출력 폴더를 덮어쓰지 않는다** | 과거 결과가 사라지면 재현 대조를 못 한다 |
| **판정 문턱을 실행 전에 박는다** | 결과를 보고 기준을 바꾸면 무엇이든 유의해진다 |
| **스크립트가 스스로 검증한다** | 입력 해시 확인, 앞 단계 수치 재현, 저장-재적재 대조. 실패하면 종료코드 2 로 멈춘다 |
| **같은 계산을 두 번 구현하지 않는다** | 불가피하면(예: 배포용 `predict.py`) 전수 대조한다 |
| **주석과 문서는 한국어** | — |

---

## 8. 더 읽을 것

| 문서 | 내용 |
|---|---|
| [`pipeline/README.md`](pipeline/README.md) | 단계별 지도와 전체 흐름도 |
| [`pipeline/01_feature_generation/FEATURES.md`](pipeline/01_feature_generation/FEATURES.md) | feature 97개의 이름·정의·주는 정보 |
| [`pipeline/03_train/TRAIN_SETTINGS.md`](pipeline/03_train/TRAIN_SETTINGS.md) | 목적함수·등급·트리·시드와 그 근거 |
| [`pipeline/04_validation/VALIDATION.md`](pipeline/04_validation/VALIDATION.md) | 채점 규칙 · 교차검증 · 대조군 |
| [`pipeline/02_feature_selection/SELECTION_RULES.md`](pipeline/02_feature_selection/SELECTION_RULES.md) | 선별 방법과 **고친 결함 4개** |
| [`pipeline/99_tools/REGRESSION.md`](pipeline/99_tools/REGRESSION.md) | 정리가 로직을 바꾸지 않았다는 증명 |
| [`pipeline/06_handout/README.md`](pipeline/06_handout/README.md) | 굳힌 모델을 받은 사람이 쓰는 법 |
| [`../analysis/README.md`](../analysis/README.md) | 이 계열을 다른 계열과 견준 결과 |
