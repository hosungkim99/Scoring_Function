# Linear_based/ — 가장 단순한 계열, 그리고 재현의 기준점

선형 회귀(Ridge)로 포즈에 점수를 매기는 계열입니다.  
세 계열 중 가장 단순하고, **다른 둘이 얼마나 나은지를 재는 잣대** 노릇을 합니다.

처음 오셨다면 [최상위 README](../README.md) 에서 문제 설명을 먼저 읽으시길 권합니다.

---

## 1. 이 폴더의 두 가지 역할

### ① 잣대

"XGBoost 가 더 낫다"는 말은 **무엇보다 낫다는 뜻인가**를 정해야 성립합니다.  
그 기준이 여기입니다.

`xgb all (centred)` 와 `ridge all (alpha=100)` 은 **입력 feature 가 완전히 같습니다.**  
그래서 둘의 차이가 곧 **학습기를 바꿔서 얻은 효과**입니다.

| | 성공률 (표적 4,603개) |
|---|---|
| XGBoost | 0.8025 |
| **Ridge** | **0.7921** |
| 기준선 (후보가 가장 많이 모인 자리) | 0.7482 |

Ridge 도 기준선보다 0.044 높습니다. **단순한 모델도 상당히 합니다.**  
XGBoost 가 거기서 더 얹는 폭은 0.010 입니다 — 작지만 통계적으로 유의합니다.

### ② 동결된 1세대 보관

`legacy_1st_gen/` 은 이 프로젝트의 **첫 번째 구현을 손대지 않고 통째로** 둔 것입니다.

---

## 2. `legacy_1st_gen/` 을 왜 통째로 두나

이런 일이 자주 생깁니다 — 코드를 정리했는데 숫자가 조금 달라졌을 때,  
**정리 때문인지 원래 그랬는지** 알 수가 없습니다.

지표 정의, 교차검증 조각을 나누는 방식, 평가용 데이터를 격리하는 방식,  
짝지은 신뢰구간을 내는 방식 — 이 중 하나라도 미세하게 달라지면  
"이번 변경이 도움이 됐나"를 말할 수 없게 됩니다.

그래서 1세대는 **대조용 기준**으로 동결했습니다.  
읽기는 해도 고치지 않습니다. 안에 있는 보조 스크립트도 빼내지 않았습니다.

```
legacy_1st_gen/
├── 1_parse_candidates.py    후보 포즈 목록
├── 2_consensus.py           후보들이 모여 있는 정도
├── 3_score_vs_gt.py         정답 대비 라벨
├── 4_train_full.py          학습과 평가
├── 5_score_candidates.py    점수 매기기
├── add_holdout.py           평가용 데이터 분리
└── add_ligand_only.py       리간드만 보는 변형
```

### `full` 이 심볼릭 링크인 이유

1세대 코드는 `full/candidates_full.csv` 를 **상대경로**로 찾습니다.  
폴더를 옮기면서 그 경로가 끊겼는데, 코드를 고치면 동결의 의미가 없어집니다.

그래서 코드는 한 줄도 건드리지 않고 `full -> ../shared/full` 링크를 놓아  
원래 경로를 되살렸습니다.

---

## 3. 폴더 구조

| 경로 | 내용 |
|---|---|
| `legacy_1st_gen/` | **동결한 1세대 전체.** 손대지 않는다 |
| `src/linear_fit.py` | 2세대 선형 학습 코드 (71줄) |
| `full` | `../shared/full` 로 가는 심볼릭 링크 |
| `out/models/<이름>/` | 설정 하나로 돌린 결과. 지금은 `holdout`(1세대) · `evalA` · `perm` · `perm146` |
| `logs/slurm/` | 그 실행의 로그 |
| `configs/<이름>.yaml` | 설정. `default` · `evalA` · `perm` |
| `pipeline/` | 비어 있음 — 아래 설명 |

### 설정과 결과가 이름으로 짝지어집니다

```
Linear_based/configs/evalA.yaml   →   Linear_based/out/models/evalA/
                                          ├── config_used.yaml   ← 돌릴 때 쓴 설정 사본
                                          ├── results.csv
                                          └── ...
```

설정 파일의 `name:` 이 곧 출력 폴더 이름입니다. **새 scoring function 을 시험하려면
`configs/` 에 yaml 을 하나 더 만들면 됩니다** — 러너를 고칠 필요가 없습니다.

```bash
cd analysis
CONFIG=../Linear_based/configs/myidea.yaml sbatch pipeline/run_eval.sh
```

`extends:` 로 `default.yaml` 을 상속하면 공통 값을 베껴 적지 않아도 됩니다.
설정 안의 `${SF_...}` 는 저장소 루트의 `paths.env` 에서 채워집니다.
파서는 세 계열이 같은 것을 씁니다 — [`../shared/src/config_io.py`](../shared/src/config_io.py).

> 지금 `out/models/` 에 있는 네 폴더는 **이 규약이 생기기 전에** 돈 것입니다.
> 그래서 `config_used.yaml` 대신 `MIGRATION.json` 이 들어 있습니다 — 원래 어디에
> 있었고 어느 스크립트가 냈는지가 적혀 있습니다. 특히 `perm` 과 `perm146` 은
> 서로 다른 feature 묶음으로 돌았는데(physics 0·pocket 0 대 physics 73·pocket 6)
> 그때 붙인 추가 인자가 기록돼 있지 않아 설정으로 되살리지 않았습니다.

### `pipeline/` 이 비어 있는 이유

2세대 선형 코드는 아직 독립된 진입점이 없습니다.  
학습 코드 자체는 `src/linear_fit.py` 로 떼어 냈지만,  
그것을 부르는 진입점은 [`../shared/pipeline/4_train_full.py`](../shared/README.md) 에 있고  
XGBoost 와 같이 들어 있습니다.

그 진입점을 부르는 러너는 [`../analysis/pipeline/`](../analysis/README.md) 에 있습니다.

진입점이 `analysis/` 에 있으므로 **`analysis/` 에서 제출합니다.** 처음 한 번은
저장소 루트에서 `bash setup.sh` 를 돌립니다([루트 README](../README.md#4-어떻게-돌리나)).

```bash
cd analysis
sbatch pipeline/run_eval.sh        # configs/evalA.yaml  → out/models/evalA/
sbatch pipeline/run_perm.sh        # configs/perm.yaml   → out/models/perm/

# XGBoost 와 같이 돌려 둘을 맞대려면 (결과는 XGBoost_based 쪽으로 간다)
sbatch pipeline/run_xgb.sh         # ../XGBoost_based/configs/xgb1.yaml
```

그 진입점을 계열별로 쪼개면 여기에 파일이 생깁니다. 아직 그 단계가 아닙니다.

---

## 4. 쓰는 feature

[`../shared/`](../shared/README.md) 가 만든 표를 그대로 받습니다. 묶음별 성적:

| 쓴 묶음 | 성공률 |
|---|---|
| 전부 | 0.792 |
| consensus 만 | 0.783 |
| structure 만 | 0.779 |
| confidence 만 | 0.772 |
| confidence + structure (consensus 제외) | 0.771 |

**consensus 가 혼자서 거의 다 합니다.**  
정칙화 세기(alpha)를 10 · 100 · 1000 으로 바꿔도 성공률은 0.792 에서 움직이지 않습니다 —  
이 문제에서는 **모델 설정보다 어떤 숫자를 넣느냐가 훨씬 중요합니다.**

비교 결과와 그림은 [`../analysis/`](../analysis/README.md) 에 있습니다.
