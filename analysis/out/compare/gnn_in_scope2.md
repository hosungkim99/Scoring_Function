# GNN 을 ② 에 올리는 법 — 축을 test 로 좁힌다

## 전에 못 올렸던 이유와, 그중 틀렸던 것

두 가지를 들었었다. 하나는 사실이 아니었다.

**"포즈별 예측값이 없다" — 틀렸다.** `GNN_based/out/evaluate_ranking*/` 에
`{split}_predictions_{실험}.csv` 가 있고 `system_id · pose_id · pred_score` 를 담는다.
`out/train_gnn/*/` 만 보고 없다고 단정했던 것이다. 열 이름과 pose_id 표기만 다르고,
`analysis/pipeline/02b_import_gnn_predictions.py` 가 규격으로 옮긴다.

**"분할이 다르다" — 사실이었고, 이것이 진짜 장벽이었다.** GNN 은 자기 분할
(train 3,221 / val 427 / test 393)로 돌았다. 그 test 393계 중 고정 분할의 test 와
겹치는 것은 **79계뿐**이고, 나머지 314계는 다른 계열이 학습에 쓴 계다.

## 어떻게 풀었나 — 고정 분할로 다시 학습

저장된 가중치로 4,603계를 그냥 추론하면 안 된다. GNN 이 학습에 쓴 계가 섞여
누수다. 그래서 분할을 맞춰 처음부터 다시 돌린다.

    GNN_based/pipeline/01_split/make_frozen_split.py   고정 분할 -> GNN 분할 형식
    GNN_based/pipeline/03_train/shell/run_train_frozen.sh    그 분할로 재학습
    GNN_based/pipeline/04_eval/shell/run_eval_frozen.sh      test 923계 예측 덤프
    analysis/pipeline/02b_import_gnn_predictions.py           규격으로 옮김

새로 쪼개지 않는다. 기존 포즈 표의 `split` 열만 다시 매기므로 특징 추출
(`graphs.bin`)을 건드리지 않는다. 가른 방식:

    test   cv_fold = -1        923계   학습에도 모델 선택에도 쓰지 않는다
    val    cv_fold = 4         694계   조기 종료용. dev 안에서만 뗀다
    train  cv_fold = 0 ~ 3   2,986계

누수 확인도 같이 한다. `prepare_splits.py` 의 서열 클러스터 1,437개 중
고정 분할의 dev 와 test 양쪽에 걸친 것은 **0개**다.

## 그래서 ② 가 두 벌이다

| 표 | 계 | 올라가는 것 | 쓰임 |
|---|---|---|---|
| `scope2_across_models.csv` | 4,603 | Linear · XGBoost · 기준선 | 방법이 많아 순위를 넓게 본다 |
| `scope2b_across_models_frozen_test.csv` | test 교집합 | **+ GNN** | 계열끼리 맞대는 자리 |

4,603계 판에 GNN 을 못 올리는 것은 여전하다. GNN 은 고정 분할의 dev 로 학습했으니
dev 계의 점수는 제 답을 보고 낸 것이다. test 923계만이 **모든 계열에게 똑같이 처음
보는 계**다. 그래서 축을 test 로 좁히고 거기에 다 올린다.

test 안에서도 계열마다 빠진 계가 조금씩 다르다 — GNN 은 그래프가 없는 계를 못 센다.
그래서 **모든 방법이 점수를 낸 계의 교집합**만 쓴다. 그 수는 표의 `n_common` 에 있다.
