# `src/` — 여러 단계가 함께 쓰는 코드

번호 붙은 단계 스크립트는 `pipeline/` 에 있습니다. 여기에는 **그 스크립트들이 공통으로
쓰는 로직**만 둡니다.

## 왜 생겼나

예전에는 공통 로직이 번호 스크립트 안에 있었습니다. 28번이 `select_features` 를 정의하면
29번이 28번을 통째로 불러 `baseline.select_features` 로 썼고, 30번은 29번을 불러 그 안을
거쳐 28번에 닿았습니다. 그렇게 사슬이 이어졌습니다.

```
45 -> 40 -> 39 -> 38 -> 36 -> 35 -> 34 -> 33 -> 32 -> 31 -> 30 -> 29 -> 28 -> 05 -> 04 -> 03
```

`45_reselect.py` 하나를 돌리면 다른 스크립트 **15개** 가 함께 실행됐습니다. 40번을 읽으려면
28번부터 읽어야 했고, `common/paths.py` 를 세 줄 고치면 지문에 840건이 떴습니다 — 같은
변경 하나가 사슬마다 다시 보였기 때문입니다.

공유되는 부분만 이 폴더로 옮겨 그 사슬을 끊었습니다. 지금은 가장 깊은 것이 5단계이고,
48개 평균 1.4개입니다. 남은 것은 **진짜 단계 간 의존**입니다(예: 38번은 36번의 `rankdata`
를, 39번은 38번의 `load_freeze_reference` 를 씁니다).

## 파일

| 파일 | 담은 것 | 어디서 왔나 |
|---|---|---|
| [`inputs.py`](inputs.py) | 입력 역할 판정 — 어느 사슬이 단백질이고 어느 것이 리간드인가 | 03 · 05번 |
| [`matrix.py`](matrix.py) | feature 행렬의 열 규약(`KEYS`·`BASE`), 기본 모델, feature 고르기 | 28번 |
| [`rules.py`](rules.py) | 등급·경계·Top-k 규칙 (`THRESHOLD`·`BIN_SETS`·`HARD_CUT`) | 30 · 31 · 32번 |
| [`train.py`](train.py) | 학습·OOF·대조군 (`train_oof`·`evaluate_controls`) | 29 · 30 · 32번 |
| [`support.py`](support.py) | 출처 지문 — 이 실행에 코드를 보탠 파일들의 SHA-256 | 새로 씀 |

`xgb_fit.py` 는 위 재편과 무관하게 이전부터 있던 파일입니다. 번호 스크립트는 쓰지 않고,
**2세대 파이프라인**이 씁니다 — [`shared/pipeline/4_train_full.py`](../../shared/README.md)
가 세 폴더를 `sys.path` 에 올려 모델별 적합 코드를 가져오는 구조입니다.

| 파일 | 역할 |
|---|---|
| `../../Linear_based/src/linear_fit.py` | 선형 적합 |
| `xgb_fit.py` | XGBoost 적합 |
| `../../shared/src/eval_core.py` | 평가 장비 |

그래서 `load_src` 가 아니라 평범한 `import xgb_fit` 로 불립니다. 지우면
`4_train_full.py` 와 그것을 부르는 `analysis/pipeline/run_xgb.sh` 가 멈춥니다.

## 쓰는 법

`pipeline/common/paths.py` 의 `load_src` 로 부릅니다. `load_common` 과 같은 방식이고,
한 프로세스 안에서 한 벌만 읽습니다.

```python
_matrix = _paths.load_src('matrix')
KEYS = _matrix.KEYS
select_features = _matrix.select_features
```

## `common/` 과의 차이

| | 담는 것 |
|---|---|
| [`../pipeline/common/`](../pipeline/common/README.md) | 어느 프로젝트에나 통하는 밑바탕 — 경로 등록표, 입출력, 구조 파일 읽기, 평가 규칙 |
| `src/` | **이 파이프라인**의 여러 단계가 함께 쓰는 로직 |

## 옮기면서 바꾼 것

코드는 줄 단위 원문 그대로 옮겼습니다. 손댄 곳은 세 종류뿐이고 전부 "어디서 찾는가" 입니다.

- `matrix.py` 의 `BASE` — 파일 위치가 `pipeline/03_train/` 에서 `src/` 로 바뀌어 올라가는
  단계 수를 `parents[2]` → `parents[1]` 로 고쳤습니다. 가리키는 폴더는 `XGBoost_based/out`
  으로 같습니다.
- `train.py` 의 네 곳 — `ranking.group_layout` → `group_layout` 처럼, 다른 모듈을 거쳐
  부르던 것을 같은 파일 안에서 바로 부릅니다.
- `inputs.py` 의 두 곳 — `audit.rows` → `_structure.rows` 처럼, 04번을 거쳐 보던 것을
  원래 주인인 `common/structure.py` 에서 바로 봅니다.

지문으로 확인한 결과 함수 223개는 코드도 파일도 그대로, 22개는 코드가 같은 채 파일만
바뀌었고, 본문이 바뀐 45개는 **전부** 위와 같은 접두사 교체로 설명됩니다. 사라진 함수는
없습니다.
