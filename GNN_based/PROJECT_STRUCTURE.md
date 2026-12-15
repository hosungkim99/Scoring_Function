# PROJECT_STRUCTURE.md — 디렉터리 구조 및 역할 정의서

```
WORK_DIR = <프로젝트 루트>/GNN_based
```

이 프로젝트의 모든 코드·설정·실행 스크립트·산출물·로그는 아래 구조와 규칙을 따른다.

---

## 1. 전체 디렉터리 트리

```text
GNN_based/
│
├── configs/                      [설정] 실험별 하이퍼파라미터 및 경로 (YAML)
│   ├── default_config.yaml         공통 바탕 — 아래 셋이 extends 로 상속
│   ├── gat_hybrid.yaml             실험 1: Distance-aware GAT + Consensus (Baseline)
│   ├── gat_pure.yaml               실험 2: Distance-aware GAT (Consensus 제외 Ablation)
│   └── egnn_hybrid.yaml            실험 3: EGNN + Consensus
│
├── src/                          [공통 코어] 파이프라인 전반에서 import 하는 핵심 로직
│   ├── __init__.py
│   ├── graph_builder.py            gemmi + RDKit 기반 6.0Å 포켓 그래프 및 원자 피처 추출
│   ├── consensus.py                spyrmsd 기반 100x100 Pairwise RMSD 및 클러스터 밀도
│   ├── dataset.py                  LMDB/PT 로더 및 Target-grouped Batching
│   ├── models.py                   GATPoseScorer · EGNNPoseScorer 등 아키텍처
│   └── losses.py                   Dynamic Margin Ranking + Gaussian Decay Regression
│
├── pipeline/                     [실행] 단계별 실행 스크립트 및 Shell
│   ├── 01_split/
│   │   ├── prepare_splits.py       데이터 검증 및 Train/Val/Test 분할
│   │   └── shell/run_split.sh
│   ├── 02_preprocess/
│   │   ├── extract_features.py     32코어 병렬 전처리 및 피처 캐싱
│   │   └── shell/run_preprocess.sh
│   ├── 03_train/
│   │   ├── train_gnn.py            --config 인자로 실험 주입
│   │   └── shell/run_train_gat.sh · run_train_egnn.sh
│   └── 04_eval/
│       ├── evaluate_ranking.py     블라인드 테스트 및 베이스라인 비교
│       └── shell/run_eval.sh
│
├── out/                          [산출물] 스크립트 이름과 같은 폴더에 저장
│   ├── prepare_splits/
│   ├── extract_features/
│   ├── train_gnn/<exp_name>/       실험 이름별로 격리
│   └── evaluate_ranking/
│
└── logs/                         [로그] 단계별 .out / .err
    ├── 01_split/   ├── 02_preprocess/   ├── 03_train/   └── 04_eval/
```

---

## 2. 디렉터리별 역할 및 저장 규칙

### ① `configs/` — 실험 설정 관리

데이터 경로(`DATA_DIR`, CSV), 포켓 추출 반경(6.0Å), 모델 종류, 학습 하이퍼파라미터를
관리한다.

- **파이썬 코드 안에 경로를 하드코딩하지 않는다.** 실행 시
  `--config configs/<exp_name>.yaml` 로 주입받는다.
- 공통값은 `default_config.yaml` 한 곳에만 두고, 실험 파일은 `extends:` 로 상속한 뒤
  **`model:` 섹션만** 덮어쓴다. 공정한 비교를 위해 `graph:`·`train:`·`loss:` 는
  실험 파일에서 건드리지 않는다.

### ② `src/` — 핵심 라이브러리 모듈

전처리·학습·평가 스크립트가 공통으로 부르는 클래스와 함수를 모아 중복을 막는다.

- **새 GNN 아키텍처를 시험할 때 파이프라인 스크립트를 복사하지 않는다.**
  `src/models.py` 에 모델 클래스만 추가하고 `configs/` 에 YAML 한 장만 만든다.

### ③ `pipeline/{단계}/` 와 `shell/`

각 단계의 메인 `.py` 와, 그것을 실행(또는 Slurm 제출)하는 `.sh` 를 보관한다.

- 모든 `.sh` 는 표준 출력과 에러를 `logs/{단계}/<실행명>.out` · `.err` 로 보낸다.

### ④ `out/{script_name}/` — 스크립트별 산출물

각 스크립트의 결과는 **반드시 자기 스크립트 이름과 같은** `out/` 하위 폴더에 저장한다.

> **[필수 규칙] 모든 산출물 폴더에는 `README.md` 가 있어야 한다.** 그 폴더만 열어봐도
> 파일 하나하나가 무엇이고, 어떤 열·키를 담고 있고, 다음 단계가 어떻게 쓰는지 알 수
> 있어야 한다.
>
> **생성은 파이프라인 스크립트가 하지 않는다.** 별도 도구
> `pipeline/99_tools/make_run_readme.py` 가 그 폴더를 **읽어서** 쓴다. 단계 스크립트는
> 자기 일만 한다.
>
> ```bash
> python pipeline/99_tools/make_run_readme.py --stage prepare_splits
> python pipeline/99_tools/make_run_readme.py --stage prepare_splits --print   # 미리보기
> ```
>
> 이렇게 나눠둔 이유:
> - 단계 스크립트가 문서 코드로 지저분해지지 않는다.
> - 설명 문구만 고칠 때 46만 포즈를 다시 돌리지 않아도 된다.
> - 이미 만들어 둔 과거 산출물 폴더에도 나중에 붙일 수 있다.
>
> 규칙:
> - 렌더링은 `src/run_readme.py` 하나를 공유한다. 단계마다 따로 만들지 않는다.
> - 숫자는 **그 폴더의 리포트 JSON에서 읽는다.** 손으로 적지 않으므로 데이터가 바뀌면
>   도구를 다시 돌리기만 하면 된다.
> - 각 파일 항목에는 `role`(한 줄 역할), `columns` 또는 `keys`(열·키 구조),
>   `next_step`(다음 단계가 어떻게 쓰는지)을 반드시 적는다. 누수나 분모처럼
>   잘못 쓰기 쉬운 점은 `caution` 에 적는다.
> - **새 단계를 만들면 `make_run_readme.py` 의 `STAGES` 에 명세 함수를 하나 더 쓴다.**
>   그 단계는 그때 완성된 것으로 본다.

**`out/prepare_splits/`** (`prepare_splits.py`)

| 파일 | 내용 |
|---|---|
| `train.csv` · `val.csv` · `test.csv` | 세트별 pose 단위 마스터 테이블 — 타겟 ID, 포즈 경로, `sc_rmsd` 라벨 |
| `dataset_summary.json` | 총 유효 타겟 수(4,603), 결측치 검증 결과, `sc_rmsd` 분포 요약 |
| `system_split.csv` | 시스템 단위 `system_id, group_key, split` |
| `system_label_stats.csv` | 시스템별 pose·라벨·near-native 수, best `sc_rmsd` |
| `path_audit.csv` | 시스템별 `.cif`/`summary.json`/`.smi`/`target.fasta` 존재 감사 |
| `step1_report.json` | 경로 해석·라벨 분포·분할·누수 감사 전체 기록 |
| `resolved_paths.json` | 다음 단계가 읽는 고정 경로 |

**`out/extract_features/`** (`extract_features.py`)

| 파일 | 내용 |
|---|---|
| `processed_graphs.lmdb` (또는 `.pt` 디렉터리) | 46만 포즈의 3D 원자 그래프 + Consensus 피처 + `summary.json` 신뢰도 피처 + `sc_rmsd` 라벨. **모든 GNN 모델이 100% 공유** |
| `feature_scaler.pkl` | 수치형 글로벌 피처(Consensus/Confidence) 정규화 Mean/Std |

**`out/train_gnn/{exp_name}/`** (`train_gnn.py`)

| 파일 | 내용 |
|---|---|
| `best_model.pt` | Validation Top-1 Success Rate(`sc_rmsd < 2.0`) 최고 시점 가중치 |
| `last_model.pt` | 마지막 epoch 가중치 |
| `training_history.csv` | epoch별 Train/Val Loss, Val Top-1 Success Rate, Spearman |
| `config_used.yaml` | 그 실험에 쓴 설정 파일 사본 |

**`out/evaluate_ranking/`** (`evaluate_ranking.py`)

| 파일 | 내용 |
|---|---|
| `<split>_predictions_{exp_name}.csv` | 그 split 타겟별 100 포즈의 `pred_score`, `pred_rank`, 실제 `sc_rmsd` |
| `benchmark_comparison.csv` | GNN 모델들 + 베이스라인(모델 자체 `ranking_score`/ipTM, 순수 Consensus, Pure GNN Ablation, Random)의 Top-1/3/5 Success Rate, 평균 `sc_rmsd`, Spearman 최종 성적표 |

### ⑤ `logs/{단계}/`

각 단계의 `.out`·`.err` 를 보관해 오류 추적과 실행 시간 모니터링에 쓴다.

---

## 3. 쓰기 보호 (별도 규칙)

- `DATA_DIR` 은 **읽기 전용**이다. 그 아래에 파일을 만들거나 고치거나 지우지 않는다.
- 모든 쓰기는 `WORK_DIR` 안에서만 일어난다. `prepare_splits.py` 의 `_guard_write()` 가
  경로를 검사하고, 심볼릭 링크 우회도 막으며, `TMPDIR`·`XDG_CACHE_HOME` 도 `WORK_DIR`
  안으로 재지정한다.
