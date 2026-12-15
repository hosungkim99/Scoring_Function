# 03_train/ — 학습기를 만들고 굳힌다

feature 행렬로 pose 스코어링 모델을 학습합니다. 목적함수·등급·트리 설정과 그 **근거**는
[TRAIN_SETTINGS.md](TRAIN_SETTINGS.md) 에 있습니다.

## 순서

```
28 베이스라인  ->  29 랭킹(목적함수 교정)  ->  30 등급 relevance  ->  31 결합(규칙 내장)
                                                                         v
                                              37 굳히기  <-  (02_feature_selection/34)
                                                                         v
                                              40 학습기 사다리 (가장 단순한 형태 찾기)
```

28번이 드러낸 것을 29번이 고치고, 29번이 드러낸 것을 30번이 고치는 식으로 **한 단계가
앞 단계의 결함을 교정하는 사슬**입니다. 그 사슬은 *이야기*의 순서이지 *코드*의 순서가
아닙니다.

예전에는 뒤 번호가 앞 번호를 `importlib` 로 통째로 불러 그 안의 함수를 썼습니다. 그래서
45번을 돌리면 28번까지 15단계가 함께 실행됐고, 40번을 읽으려면 28번부터 읽어야 했습니다.
지금은 공유되는 부분이 [`../../src/`](../../src/README.md) 에 있고, 28~31번은 서로를
부르지 않습니다.

```python
_matrix = _paths.load_src('matrix')    # KEYS · BASE · select_features · value_qa
_rules  = _paths.load_src('rules')     # THRESHOLD · BIN_SETS · relevance_from_sc
_train  = _paths.load_src('train')     # build_ranker · pairable_systems · train_oof
```

같은 계산을 두 번 구현하지 않는다는 규칙은 그대로입니다 — 가져오는 자리만 바뀌었습니다.

## 스크립트

| 번호 | 역할 | 출력 (`out/<여기>/`) | 러너 |
|---|---|---|---|
| **28** | 베이스라인. 통합 feature 행렬로 스코어링 모델을 학습하고 Top-5 로 평가 | `baseline/` | `28_run_baseline.sh` |
| **29** | 랭킹 모델. 28번이 드러낸 **목적함수 오지정**을 교정 | `ranking/` | `29_run_ranking.sh` |
| **30** | 등급 relevance 모델. `sc_rmsd` 를 이진화하지 않고 학습 신호로 쓴다 | `graded/` | `30_run_graded.sh` |
| **31** | 2차. 선택 규칙 내장 + k 동시 보고 + feature 표현 결합 | `combined/` | `31_run_combined.sh` |
| **37** | 산출물. 확정된 scoring function 을 **쓸 수 있는 파일로** 굳힌다 | `final_model/` | `37_run_freeze.sh` |
| **40** | 학습기 사다리. "B1 과 같은 성능을 내는 가장 단순한 형태" 를 dev 에서 찾는다 | `ladder/` | `40_run_ladder.sh` |

## 돌리는 법

```bash
sbatch pipeline/03_train/shell/37_run_freeze.sh --tag v1
```

```bash
sbatch pipeline/03_train/shell/40_run_ladder.sh --tag first
```

## 알아둘 것

- **GPU 를 일부러 쓰지 않습니다.** 세 가지 이유 — ① dev 학습 행렬이 368,000 × 7 ≈ 10MB 라
  전송 오버헤드가 학습보다 크다 ② **재현성이 깨진다**(GPU 히스토그램 집계가 비결정적
  순서로 더해져 같은 시드에서도 마지막 자리가 흔들리고, 그러면 `seed_std` 에 하드웨어
  잡음이 섞여 36번 분산분해의 잡음 항이 오염된다) ③ `--gres=gpu` 는 큐에 걸린다.
  37번의 v1/v2 sha256 바이트 일치가 CPU 결정성을 실측으로 뒷받침했습니다.
- **`--mem` 을 절대 지정하지 않습니다.** 이 클러스터의 Slurm 이 각 노드에 1MB RAM 이
  있다고 믿고 있어서 `--mem=16G` 를 주면 거부됩니다.
- **40번은 test 를 열지 않습니다.** dev out-of-fold(18번 클러스터 폴드)로만 잽니다.
- 30·31 에 **같은 이름의 `relevance_from_sc` 가 서로 다른 코드로** 있습니다
  (30: `(sc, scheme)`, 31: `(sc, bins, scheme)`). 사슬이 31→30 이므로 32~45 는 31 의
  것을 봅니다. 합치면 로직이 바뀌어 Phase 3 에서 손대지 않았습니다.
- `build_ranker` 도 29·30 에 다르게 있습니다. 같은 이유로 그대로 뒀습니다.
