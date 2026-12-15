# out/ — 실행 기록 색인

`pipeline/99_tools/make_out_index.py` 가 **폴더를 직접 읽어 만듭니다.**  
손으로 고치지 마세요. 폴더가 늘면 다시 돌리면 됩니다.

생성 2026-12-14 · 폴더 13개

## 읽는 법

```
out/<스크립트 이름>/            그 스크립트가 남긴 것
out/<스크립트 이름>_<꼬리>/     같은 스크립트를 조건 바꿔 다시 돌린 것
```

아래 수치는 각 폴더의 `RUN_COMPLETE.json` · `*_report.json` 에서  
**그 실행이 스스로 적어 둔 값**을 꺼낸 것입니다.

| 폴더 | 만든 스크립트 | 파일 | 용량 | 그 실행이 남긴 수치 | 문서 |
|---|---|---|---|---|---|
| `aggregate_by_difficulty` | `04_eval/aggregate_by_difficulty.py` | 3 | 159K | — | — |
| `analyze_failures` | `99_tools/analyze_failures.py` | 6 | 97K | — | — |
| `evaluate_ranking` | `04_eval/evaluate_ranking.py` | 90 | 226M | split test · 계 393 · 채점자 40 · 최고 `gat_recipe` | ○ |
| `evaluate_ranking_frozen` | `04_eval/evaluate_ranking.py` | 15 | 49M | split test · 계 826 · 채점자 28 · 최고 `gat_hybrid_frozen` | ○ |
| `evaluate_ranking_test_full` | `04_eval/evaluate_ranking.py` | 29 | 60M | split test · 계 393 · 채점자 40 · 최고 `gat_recipe` | ○ |
| `evaluate_ranking_test_keep` | `04_eval/evaluate_ranking.py` | 29 | 51M | split test · 계 331 · 채점자 40 · 최고 `cons_nn1_total` | ○ |
| `evaluate_ranking_test_keep2 ⚠` | `04_eval/evaluate_ranking.py` | 71 | 167M | split val · 계 427 · 채점자 40 · 최고 `gat_success` | ○ |
| `evaluate_ranking_val_keep` | `04_eval/evaluate_ranking.py` | 72 | 393M | split val · 계 427 · 채점자 40 · 최고 `gat_success` | ○ |
| `extract_features` | `02_preprocess/extract_features.py` | 9 | 1G | 그래프 404,063개 누적 · 마지막 실행에서 계 45개 추가 | ○ |
| `prepare_splits` | `01_split/prepare_splits.py` | 14 | 150M | — | ○ |
| `prepare_splits_frozen` | `01_split/make_frozen_split.py` | 6 | 151M | split train 2986 / val 694 / test 923 | ○ |
| `train_classical` | `03_train/train_classical.py` | 3 | 80M | — | — |
| `train_gnn` | `03_train/train_gnn.py` | 13 | 34M | — | ○ |

### 아직 폴더 문서가 없는 곳

`make_run_readme.py` 에 그 단계의 명세가 없어서입니다.  
명세를 더하면 생깁니다 — 그 파일의 `STAGES` 를 보세요.

- `aggregate_by_difficulty`
- `analyze_failures`
- `train_classical`

## ⚠ 이름과 내용이 어긋나는 폴더

예전에는 `evaluate_ranking.py` 가 고정된 폴더에만 쓸 수 있어서,  
돌린 뒤 사람이 손으로 폴더 이름을 바꿔 두었습니다.  
그 과정에서 이름과 내용이 어긋난 것이 남았습니다.

| 폴더 | 이름이 말하는 것 | 기록에 있는 것 |
|---|---|---|
| `evaluate_ranking_test_keep2` | test | **val** |

**이름을 고치지 않습니다.** 지나간 실행의 기록이고,  
과거 문서가 이 이름으로 가리키기 때문입니다.  
지금은 `evaluate_ranking.py --out-name` 으로 처음부터 제 이름을 줍니다.
