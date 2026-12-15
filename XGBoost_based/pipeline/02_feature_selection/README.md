# 02_feature_selection/ — 몇 개가 실제로 필요한가

feature 를 만든 뒤, **그중 무엇이 실제로 도움이 되는지** 고릅니다. 선별은 학습·검증과 한
덩어리(루프)이므로 `../03_train/` 과 `../04_validation/` 을 함께 보세요.

방법·기준과 **고친 결함 4개**는 [SELECTION_RULES.md](SELECTION_RULES.md) 에 있습니다.
45번 `second` 의 **결과**만 서버 계산이 끝난 뒤에 더합니다.

## 순서

```
32 중요도 사다리 + 후보군 제외
      v
33 조합 탐색 (단독 무의미 + 묶으면 유의미)
      v
34 최종 집합 확정 (조합을 여러 개 쓰면 더 좋은가)   ->  ../05_test/35
      v
36 부분집합 분포 ("집합 선택이 얼마나 중요한가")
      v
45 재선별 (44번 후보 67개를 고친 규칙으로)
```

## 스크립트

| 번호 | 역할 | 출력 (`out/<여기>/`) | 러너 |
|---|---|---|---|
| **32** | 중요도 사다리와 후보군 제외를 한 작업에서 평가 | `feature_selection/` | `32_run_selection.sh` |
| **33** | 조합 탐색. 단독으로는 무의미하지만 묶으면 유의미해지는 조합 찾기 | `combination/` | `33_run_combination.sh` |
| **34** | 최종 집합 확정. 조합을 여러 개 쓰면 더 좋은가 | `union/` | `34_run_union.sh` |
| **36** | "feature 집합 선택이 얼마나 중요한가" 를 분포로 답한다 | `subset_dist/` | `36_run_subsets.sh` |
| **45** | 재선별. 44번 후보 67개 중 **도움이 되는 것**을 고친 규칙으로 고른다 | `reselect/` | `45_run_reselect.sh` |

## 돌리는 법

```bash
sbatch pipeline/02_feature_selection/shell/32_run_selection.sh --tag v44
```

```bash
sbatch pipeline/02_feature_selection/shell/45_run_reselect.sh --tag first
```

## 알아둘 것

- **32번은 단계 스크립트이면서 공통 함수 창고**였습니다. `prepare_groups`·`group_randoms`·
  `evaluate_scores`·`evaluate_controls`·`train_oof` 는 33~39번도 쓰므로
  [`../../src/train.py`](../../src/README.md) 로 옮겼습니다. 32번에는 같은 이름의
  호환 별칭만 남아 있고, 33번 이후는 32번을 부르지 않습니다.
  Phase 3 에서 `hits_from_order` 와 `HEADLINE_RULE` 만 `common/evaluate.py` 로 옮겼고,
  나머지는 지시문이 지명하지 않아 제자리에 뒀습니다.
- **사전 등록이 이 폴더의 규율입니다.** 판정 문턱과 "무엇을 고르지 않는다" 를 실행 전에
  코드 상수로 박고 보고서에 찍습니다(`pick_config` 가 그 규칙입니다). 결과를 보고 문턱을
  바꾸는 것을 막기 위함입니다.
- **36번과 45번은 test 를 엽니다** (`--reuse-test`). test 는 설계 결정에 쓰지 않는 것이
  규율인데 35·36번에서 두 번 열렸습니다. 다음 사이클은 처음부터 이 규율을 세워야 합니다.
- 36번은 `02_feature_selection` 에 두었지만 하는 일은 **선별의 분산 분해**입니다. 평가
  하네스는 `../04_validation/` 에 있습니다.
