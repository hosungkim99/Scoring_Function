# 06_handout/ — 남에게 건네는 것

**이 폴더에는 스크립트가 없습니다.** 산출물을 만드는 코드는 `../03_train/37_freeze_model.py`
이고, 산출물 자체는 `out/models/37_run_freeze_v2/` 에 있습니다. 이 문서는 **그걸
받은 사람이 쓰는 법**입니다.

## 받는 것

```
out/models/37_run_freeze_v2/
  model.json               1단 모델 (지정 시드 20261102 의 xgboost booster)
  model_seed*.json         시드별 모델 5개 (잡음 크기를 재려면 필요)
  feature_order.json       열 순서 — 이게 제일 중요하다
  spec.json                2단 구조 전체 명세 (점수 + 선택 규칙)
  predict.py               추론 스크립트
  provenance.json          어느 데이터·어느 코드로 나왔는지
  selfcheck.json           굳힌 뒤 자체 검증 결과
  freeze_report.json       굳히기 실행 보고
```

## 쓰는 법

```bash
python predict.py --poses <poses.parquet> --k 5 --out top5.csv
```

`poses.parquet` 은 pose 마다 한 행이고 **`feature_order.json` 의 7개 열**을 가져야 합니다.

## 반드시 지켜야 하는 세 가지

**① 열 순서.** xgboost 는 열 이름을 보지 않고 **위치만** 봅니다.

```
affinity_score_only
cnn_affinity_score_only
cnn_score_score_only
lig_bond_len_max_A
ligand_sasa_complex_A2
pl_min_distance_A
top_pocket_score
```

이 순서대로 행렬을 만들지 않으면 **오류 없이 틀린 점수**가 나옵니다. 그래서
`feature_order.json` 에 `order_matters: true` 가 박혀 있습니다.

**② 결측은 `NaN` 그대로.** `0` 으로 채우면 안 됩니다. 부스팅이 결측을 분기로 다루므로
"값이 0" 과 "값을 모름" 이 섞입니다. 각 feature 가 언제 `null` 이 되는지는
`../01_feature_generation/FEATURES.md` 에 있습니다.

**③ 모델만 쓰면 반쪽입니다.** scoring function 은 **점수(1단) + 선택 규칙(2단)** 입니다.
`ruleA` 없이 점수 내림차순으로 k개를 고르면 **test k=3/5 이득의 대부분을 잃습니다** —
모델이 1등은 잘 고르지만 2~5등에서 비슷한 포즈끼리 뭉치기 때문입니다. `predict.py` 가
2단을 포함합니다. 직접 구현하려면 `spec.json` 의 `stage2_rule` 을 보세요.

## 추론 비용 — 모델은 공짜다

새 타깃 1개, 100 pose, 8코어 기준.

| 단계 | 호출 | 시간 |
|---|---|---|
| gnina `--score_only` | 100 | 약 500초 (8.3분) |
| P2Rank | 100 | 수 분 |
| 자체 계산 3개 | 100 | 수 초 |
| 모델 예측 | 1 | ~0 |

**비용은 전부 feature 추출이고 그중 gnina 가 가장 큽니다.** 7개 feature 중 3개가
gnina 에서 오고 1개가 P2Rank 에서 옵니다 — 외부 도구 두 개가 필요합니다.

## 정직한 이름

이것은 **"co-folding pose 재순위화기(GT-free Top-k 선별)"** 입니다
(`spec.json` 의 `name`). 결합 친화도 예측기가 아니고, 구조 생성기도 아닙니다.
이미 생성된 100개 pose 중에서 정답에 가까운 것을 **고르는** 일만 합니다.

`affinity_score_only` 단독과 test 에서 구분되지 않았다는 사실도 함께 전해야 합니다 —
자세한 것은 `../07_benchmark/BENCHMARK.md` (서버 결과를 받은 뒤 작성).

## 추적 기록에 대한 주의

`provenance.json` 에 `script_sha256` 와 체인 11개 파일의 `support_sha256` 가 있습니다.
**폴더 정리(Phase 1~3) 로 그 파일들 내용이 바뀌어 12개 전부가 현재 트리와 다릅니다.**

굳힌 모델 자체는 영향이 없습니다 — 저장된 JSON 이고 좌표도 가중치도 그대로입니다.
굳힐 때의 코드가 필요하면 **커밋 `74661ae` (정리 전 원본)** 에서 꺼내세요. 거기서 12개
중 10개가 일치합니다. 나머지 2개(`32_feature_selection.py` ·
`03_select_representative_systems.py`)는 **정리와 무관하게** 이미 어긋나 있었습니다 —
굳힌 뒤(2026-11-06) 커밋 시점(11-11) 사이에 그 둘이 수정됐습니다.
