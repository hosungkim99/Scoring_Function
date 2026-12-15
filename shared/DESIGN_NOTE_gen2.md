> **읽는 법.** 이 글은 2026-10-01 에 2세대(`new_pipeline/`)를 만들며 쓴 설계 기록이다.
> 2026-12 재편으로 폴더 이름이 바뀌었다 — 여기 적힌 `new_pipeline/` 은 지금의
> `shared/pipeline/`, `pipeline/` 은 `../Linear_based/legacy_1st_gen/`,
> `runners/` 는 `shared/pipeline/` 과 `../analysis/pipeline/` 이다.
> `Scoring_bluescript.md` 는 이 저장소에 없다 — 1세대 작업 폴더에 있던 설계도이고
> 재편 때 옮기지 않았다. 아래 본문에서 이름만 남기고 링크는 풀어 두었다.
> 그 밖의 본문은 **그때의 기록이므로 고치지 않는다.**

# new_pipeline

`Scoring_bluescript.md` 의 설계도에 맞춰 작업하는 폴더다.
`pipeline/`과 `physics_features.py`는 **지금까지의 결과를 재현할 수 있도록 그대로 남겨 둔다.**

## 왜 폴더를 나눴나

설계도의 4단계(해로운 feature 배제)와 6단계(선별 루프)가 기존 코드와 어긋난다.
그런데 기존 코드에는 **바꾸면 안 되는 평가 장비**가 섞여 있다 — 지표 정의, fold 생성,
홀드아웃 격리, 짝비교 부트스트랩, 부분집합, 비교 대상. 이게 미세하게라도 달라지면
**과거 숫자와 대조할 수 없게 되어** "이번 변경이 도움이 됐나"를 말할 방법이 사라진다.

그래서 기존 것을 지우지 않고 복사한 뒤, 여기서만 고친다.

## 현재 상태 (2026-10-01)

| 파일 | 원본 | 앞으로 |
|---|---|---|
| `1_parse_candidates.py` | `pipeline/` 복사본 | 그대로 쓴다 |
| `2_consensus.py` | 〃 | **contact-lDDT 지표 추가** |
| `3_score_vs_gt.py` | 〃 | 그대로 쓴다 |
| `4_train_full.py` | 〃 | **`eval_core.py` + `4_select_train.py`로 쪼갠다** |
| `5_score_candidates.py` | 〃 | 형태가 바뀌면 다시 쓴다 |
| `8_physics_features.py` | `physics_features.py` 복사본 | 그대로 쓴다 |
| `6_contacts.py` | — | **신규** (원소쌍 접촉 36개) |
| `7_pocket.py` | — | **신규** (P2Rank 포켓 5개) |

## 쪼갠 뒤 검증법

`4_train_full.py`를 쪼갠 직후, **기존 설정 그대로 한 번 돌려 `grp3` 로그와 같은 숫자가
나오는지** 확인한다. 나오면 평가 장비가 안 깨진 것이고, 그때부터 새 루프를 붙인다.

## 실행

runner는 한 벌만 쓴다. `PIPE`로 어느 폴더를 쓸지 고른다.

```bash
sbatch runners/run_full_features.sh              # 기존 pipeline (기본값)
PIPE=$WORK/new_pipeline sbatch runners/run_full_features.sh   # 새 폴더
```
