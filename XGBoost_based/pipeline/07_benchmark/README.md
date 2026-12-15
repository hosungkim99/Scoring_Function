# 07_benchmark/ — 기존 점수 하나보다 나은가

굳힌 모델을 **가장 강한 대조군**과 같은 시스템 위에서 짝지어 비교합니다. 이 폴더가
따로 있는 이유는, "우리 것이 좋다" 를 재는 자리와 "무엇을 고를까" 를 재는 자리
(`../02_feature_selection/`) 를 섞지 않기 위해서입니다.

`BENCHMARK.md` (대조군·방법·결과·해석·시각자료) 는 **아직 쓰지 않았습니다** — 39번
결과가 로컬에 없어 서버에서 받은 뒤에 씁니다.

## 스크립트

| 번호 | 역할 | 출력 (`out/<여기>/`) | 러너 |
|---|---|---|---|
| **39** | 경계별로 굳힌 모델과 **단독 대조군**을 같은 시스템 위에서 짝지어 비교 | `contrast/` | `39_run_contrast.sh` |

## 돌리는 법

```bash
sbatch pipeline/07_benchmark/shell/39_run_contrast.sh --reuse-test --tag first
```

## 알아둘 것

- **대조군은 `affinity_score_only` 단독입니다.** gnina 가 이미 내주는 점수 하나입니다.
  7개 feature 를 쓰는 트리가 그보다 나은지가 이 폴더의 질문입니다.
- **짝지어 비교합니다.** 같은 시스템에서 둘의 성공/실패를 짝지어 `mcnemar_exact`
  (짝지은 이항 정확검정) 와 `mean_se` (시스템 단위 차이의 표준오차) 를 냅니다.
  두 모델을 따로 재서 성공률을 비교하는 것보다 훨씬 민감합니다.
- `selection_inflation` 이 **사다리 꼭대기의 환상**을 잽니다 — 후보 N개 중 최댓값은
  중앙값보다 부풀려지고, 그 크기를 숫자로 냅니다.
- 39번은 **공통 함수 창고**이기도 합니다. 40·45번이 39번의 `hit_vectors`·`random_vector`·
  `build_groups`·`pick_direction` 을 그대로 씁니다 — 대조군을 세우는 방식 자체라서
  39번에 남겼습니다. `mean_se`·`mcnemar_exact`·`rate_block` 은 `common/evaluate.py` 에,
  학습·OOF 공통분은 [`../../src/train.py`](../../src/README.md) 에 있습니다.
- 39번은 `--reuse-test` 로 35번이 이미 연 test 결과를 재사용합니다. test 를 **다시
  열지 않습니다.**
