# shared/ — 계열과 무관하게 함께 쓰는 부분

후보 포즈를 읽어 들이는 일부터 feature 표를 합치는 일까지,  
**선형 계열과 XGBoost 계열이 똑같이 쓰는** 전처리와 그 산출물이 여기 있습니다.

어느 한 계열에만 쓰이는 코드는 여기 두지 않습니다.

처음 오셨다면 [최상위 README](../README.md) 에서 문제 설명을 먼저 읽으시길 권합니다.

---

## 1. 여기서 만드는 것

```
co-folding 결과 파일들
        │
        ▼
1_parse_candidates.py    포즈 목록을 세운다
2_consensus.py           후보들이 서로 얼마나 모여 있는지를 잰다  ← 가장 힘이 센 feature
3_score_vs_gt.py         정답과 비교해 라벨을 만든다 (평가용. 학습 때는 안 본다)
6_structure_features.py  포즈 자체의 기하학 — 충돌, 묻힘, 접촉면
7_pocket.py              리간드가 붙는 자리의 성질
merge_full.py            위의 것을 한 표로 합친다
        │
        ▼
full/   표적 4,603개 × 포즈 100개의 feature 표 (3.9 GB)
```

이 표를 `Linear_based/` 와 `XGBoost_based/` 가 똑같이 받아 학습합니다.  
(`GNN_based/` 는 표가 아니라 원자 좌표를 직접 읽으므로 이 경로를 쓰지 않습니다.)

---

## 2. 폴더 구조

| 경로 | 내용 |
|---|---|
| `pipeline/` | 공통 스크립트 12개 + 실행 러너 6개 |
| `src/` | 두 계열이 함께 쓰는 **평가 장비** — `eval_core.py` (786줄) |
| `full/` | 합쳐 놓은 feature 표 (3.9 GB) |
| `out/` | 파이프라인 산출물 |
| `logs/` | Slurm 로그 |
| `archive/` | 쓰지 않게 된 물리 기반 feature 코드와 그 결과. 코드만 올립니다 — `physics_full.csv.gz`(86 MB)는 깃에서 뺐습니다 |
| `configs/` | 비어 있음 |

### `full/` 이 `out/` 아래가 아닌 이유

동결해 둔 1세대 코드([`../Linear_based/legacy_1st_gen/`](../Linear_based/README.md))가  
`full/candidates_full.csv` 같은 **상대경로**를 기본값으로 들고 있습니다.

`out/full/` 로 옮기면 그 기본값을 고쳐야 하는데, 1세대를 고치면 과거 숫자를  
재현할 수 없게 됩니다. 그래서 일부러 위쪽에 둡니다.

같은 이유로 `../Linear_based/full` 은 이 폴더를 가리키는 심볼릭 링크입니다.

---

## 3. `src/eval_core.py` — 평가 장비

원래는 `pipeline/4_train_full.py` 한 파일(1,629줄)에  
선형 코드와 XGBoost 코드가 평가 코드와 뒤섞여 있었습니다.

공통부가 80%였기에 셋으로 쪼갰습니다.

| 파일 | 줄 | 무엇 |
|---|---|---|
| `src/eval_core.py` | 786 | **공통 평가 장비** — 적재 · feature 준비 · 교차검증 조각 생성 · 보정 · 지표 · 신뢰구간 |
| `../Linear_based/src/linear_fit.py` | 71 | 선형 학습 부분만 |
| `../XGBoost_based/src/xgb_fit.py` | 92 | XGBoost 학습 부분만 |
| `pipeline/4_train_full.py` | 779 | 위 셋을 불러 쓰는 진입점 |

**왜 평가 코드를 공통으로 두나.** 지표 정의가 계열마다 조금씩 달라지면  
"어느 쪽이 더 낫다"를 말할 수 없게 됩니다. 한 곳에만 두면 그런 일이 생기지 않습니다.  
[`../analysis/`](../analysis/README.md) 의 채점기도 이 파일의 지표 정의를 그대로 씁니다.

**쪼개도 결과가 같은지 확인했습니다** — 쪼개기 전후로 산출물이 바이트까지 같았고,  
명령줄 옵션 55개도 그대로입니다.

---

## 4. 돌리는 법

러너는 자기 뿌리를 `WORK`, 어느 파이프라인을 쓸지를 `PIPE` 로 받습니다.

> **처음 한 번.** 저장소 루트에서 `bash setup.sh` 를 돌려 로그 폴더를 만들고
> `paths.env` 를 채웁니다(저장소 바깥을 가리키는 경로). 자세한 것은
> [루트 README](../README.md#4-어떻게-돌리나) 를 보세요.
>
> **러너는 이 폴더에서 제출합니다.** 제출한 폴더가 곧 작업 폴더가 되고 `logs/` 도
> 그 기준입니다 — `#SBATCH` 줄에서는 쉘 변수가 확장되지 않아 절대경로를 쓸 수 없습니다.

```bash
cd shared
sbatch pipeline/run_full_features.sh                 # 기본값 = 2세대 (pipeline/)

# 동결한 1세대로 돌리고 싶을 때
PIPE=$PWD/../Linear_based/legacy_1st_gen sbatch pipeline/run_full_features.sh
```

`PIPE` 기본값은 재편 때 1세대에서 2세대로 바뀌었습니다.  
2세대 `2_consensus.py` 는 1세대의 **완전한 상위집합**이라(삭제 0줄, 추가 82줄)  
결과 열이 더 생길 뿐 줄지 않습니다.

계산은 전부 Slurm(`sbatch`)으로 제출합니다. 공용 서버라 로그인 노드에서 직접 돌리지 않습니다.

---

## 5. "세대" 라는 말에 대하여

이 저장소는 같은 문제를 세 번 다시 지었습니다. 앞의 것을 지우지 않았습니다 —  
과거 숫자를 재현해 봐야 "이번 변경이 정말 도움이 됐나"를 말할 수 있기 때문입니다.

| 세대 | 지금 어디 | 무엇 |
|---|---|---|
| 1세대 | [`../Linear_based/legacy_1st_gen/`](../Linear_based/README.md) | 선형 모델만. 동결 |
| **2세대** | **이 폴더의 `pipeline/`** | 선형 + XGBoost 를 한 파일에서 |
| 3세대 | [`../XGBoost_based/`](../XGBoost_based/README.md) | 단계를 번호로 쪼갠 본체 |

2세대를 만들 때 **왜 폴더를 나눴는지**는 따로 적어 두었습니다 —
[`DESIGN_NOTE_gen2.md`](DESIGN_NOTE_gen2.md) 입니다. 2026-10 에 쓴 기록이라
폴더 이름이 지금과 다릅니다(그 문서 머리에 대응표를 달아 두었습니다).
본문은 **그때의 판단을 남기려고 고치지 않았습니다.**
