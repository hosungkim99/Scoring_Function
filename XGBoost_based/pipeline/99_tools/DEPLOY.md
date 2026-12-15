# DEPLOY.md — 서버 반영 (Phase 5)

> **경로 안내.** 2026-12 에 모델 학습·선별 산출물이 `out/models/<러너이름[_태그]>/` 한곳으로
> 모였습니다. 아래 본문에 나오는 `out/ladder/` · `out/final_model/` · `out/baseline/` ·
> `out/feature_selection/` · `out/reselect/` 는 **그때의 자리**입니다. 폴더 이름(번호 포함)은
> 그대로이므로 `out/models/` 아래에서 같은 이름으로 찾으면 됩니다.  
> 본문은 그때의 기록이므로 고치지 않습니다.

**이 채팅은 서버를 건드리지 않았습니다.** 아래는 손으로 실행할 절차와 그 근거입니다.
`ssh`·`rsync`·`scp` 를 한 번도 돌리지 않았고, 정리는 전부 로컬에서만 했습니다.

```
로컬   C:\Users\08hsk\OneDrive\Desktop\Scoring_Function\pipeline\
서버   <프로젝트 루트>/XGBoost_based/pipeline/
```

---

## 가장 중요한 위험 — 옛 평면 파일이 남으면 옛 코드가 돈다

정리로 `pipeline/40_learner_ladder.py` 가 `pipeline/03_train/40_learner_ladder.py` 로
옮겨졌습니다. **그냥 덮어쓰기만 하면 서버에 두 벌이 생깁니다.**

```
pipeline/40_learner_ladder.py          <- 옛 파일. 지워지지 않으면 남는다
pipeline/40_run_ladder.sh              <- 옛 러너. script_path 가 옛 .py 를 가리킨다
pipeline/03_train/40_learner_ladder.py <- 새 파일
pipeline/03_train/shell/40_run_ladder.sh     <- 새 러너
```

이 상태에서 손에 익은 `sbatch pipeline/40_run_ladder.sh` 를 치면 **옛 러너가 옛 코드를
돌립니다.** 오류도 안 나고 결과도 나옵니다 — 가장 나쁜 종류의 사고입니다.

그래서 **삭제가 선택이 아니라 필수**입니다. `--delete` 를 반드시 씁니다.

## 순서

### 0. 큐가 비었는지 확인

다른 채팅이 45번을 돌리고 있을 수 있습니다. **돌고 있는 작업은 이미 코드를 읽었으므로
안전하지만, 반영 중에 시작되는 작업은 반쪽 트리를 읽습니다.**

```bash
squeue -u $USER
```

비어 있을 때만 다음으로 갑니다.

### 1. 서버의 현재 pipeline/ 을 백업

되돌릴 길을 먼저 만듭니다. 쓰기 허용 루트 안이고 **추가만** 하므로 기존 결과를 건드리지
않습니다.

```bash
cd <프로젝트 루트> && cp -a pipeline pipeline_before_cleanup_$(date +%Y%m%d)
```

### 2. 반영 — 먼저 `--dry-run` 으로 본다

`--delete` 가 무엇을 지울지 눈으로 확인합니다. **99개쯤이 지워진다고 나와야 정상입니다**
(옛 평면 파일 `.py` 47 + `.sh` 53 과 빈 `feature_generation/`).

```bash
rsync -avn --delete --exclude '__pycache__' ./pipeline/ <사용자>@<서버>:<프로젝트 루트>/XGBoost_based/pipeline/
```

목록이 맞으면 `-n` 을 떼고 실행합니다.

```bash
rsync -av --delete --exclude '__pycache__' ./pipeline/ <사용자>@<서버>:<프로젝트 루트>/XGBoost_based/pipeline/
```

**`out/` 과 `logs/` 는 보내지 않습니다.** `pipeline/` 만 동기화합니다.

### 왜 한 번에 보내나 — 쪼개 보낼 때의 순서

한 명령으로 보내는 게 안전하지만, 나눠 보내야 한다면 이 순서입니다.

| 순서 | 대상 | 이유 |
|---|---|---|
| 1 | `pipeline/common/` | **등록표가 없으면 47개 스크립트 전부 멈춘다.** 가장 먼저 |
| 2 | `pipeline/99_tools/` | 반영 직후 검증에 쓰는 도구 |
| 3 | `pipeline/00_dataset/` ~ `pipeline/07_benchmark/` | 단계 스크립트와 러너 |
| 4 | `pipeline/*.md` | 문서 |
| 5 | **옛 평면 파일 삭제** | 위 "가장 중요한 위험" |

쪼개 보내는 중간 상태에서는 **작업을 제출하지 마세요.** 1번이 끝나기 전에는 모든
스크립트가 `common/paths.py 를 찾지 못했습니다` 로 멈춥니다.

### 3. 반영 확인 — 코드를 돌리기 전에

**① 등록표가 47개를 다 찾나**

```bash
python -c "import importlib.util; s=importlib.util.spec_from_file_location('p','pipeline/common/paths.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print('등록', m.verify())"
```

`등록 47` 이 나와야 합니다. 하나라도 빠지면 거기서 멈춥니다 — 그게 `verify()` 를 둔
이유입니다.

**② 러너 53개 문법**

```bash
for f in pipeline/*/[0-9][0-9]_*.sh; do bash -n "$f" || echo "문법오류 $f"; done
```

**③ 옛 평면 파일이 정말 지워졌나**

```bash
ls pipeline/[0-9][0-9]_*.py pipeline/[0-9][0-9]_*.sh 2>/dev/null || echo "옛 평면 파일 없음 (정상)"
```

**④ 트리가 로컬에서 검증한 것과 같나** — 이게 핵심 확인입니다.

```bash
python pipeline/99_tools/fingerprint.py --phase server
```

로컬의 `phase4_files.json` 과 서버의 `phaseserver_files.json` 을 비교합니다. 함수 AST
해시가 전부 같아야 합니다. 경로 상수는 `<루트>` 이후만 적히므로 기계가 달라도 같은 값이
나옵니다.

## 4. 숫자 회귀 — 로컬에서 못 한 몫

로컬에 xgboost 가 없고 기준 출력 폴더도 없어서 **이 세 숫자는 서버에서만 확인할 수
있습니다.** 지금까지의 검증은 "로직이 같다" 를 함수 단위로 증명했지만 "같은 숫자가
나온다" 를 증명하지 않았습니다.

| 번호 | 맞아야 하는 값 | 기존 폴더 |
|---|---|---|
| **40** | 칸 7 OOF k1 **+0.0494** · 칸 12 **+0.0400** | `out/ladder/40_run_ladder_second` |
| **39** | B1 test k1 **+0.0382** · 자기 점검 **13/13** | `out/contrast/39_run_contrast_first` |
| **44** | 후보 **67** (42+25) · 자기 점검 **7/7** | `out/feature_matrix_all/44_run_integrate_v2_v2` |

> **2026-11-18 주의** — 44 가 `feature_matrix_v2_0.2.0` 으로 바뀌어 위 기대값이 더는 맞지 않습니다.
> 중복 3개(`ligand_pocket_probability` · `top_pocket_probability` · `ligand_sasa_complex_A2`)와
> 거의 상수 4개(`lig_short_bonds` · `salt_bridge_pairs` · `lig_long_bonds` · `lig_internal_clashes`)를
> 일부러 뺐으므로 **후보 60 · 자기 점검 10/10** 이 새 기대값입니다. 44 의 함수 해시도 의도적으로
> 달라졌으니 `fingerprint.py` 대조에서 44 가 어긋나는 것은 정상입니다(다른 번호가 어긋나면 사고).
> 정리 자체의 회귀는 40·39 두 줄로 판단하세요.

**기존 폴더를 덮어쓰지 못합니다**(스크립트가 `FileExistsError` 로 막습니다). 새 `--tag` 로
돌리고 숫자를 손으로 대조하세요.

```bash
sbatch pipeline/03_train/shell/40_run_ladder.sh --tag second_recheck --post-hoc
```

```bash
sbatch pipeline/07_benchmark/shell/39_run_contrast.sh --reuse-test --tag first_recheck
```

```bash
sbatch pipeline/01_feature_generation/shell/44_run_integrate_v2.sh --tag v2_recheck
```

비교 기준: **parquet·csv 는 바이트 동일**해야 합니다. **json 은 경로·`elapsed`·`sha` 키를
뺀 뒤 동일**해야 합니다(그 세 종류는 당연히 달라집니다).

숫자가 다르면 **`74661ae` 로 되돌리고** 무엇이 달라졌는지 지문으로 좁히세요.

## 5. 되돌리는 법

```bash
cd <프로젝트 루트> && rm -rf pipeline && mv pipeline_before_cleanup_<날짜> pipeline
```

로컬 git 에서 정리 전 상태를 꺼낼 수도 있습니다.

```bash
git -C <로컬> archive 74661ae pipeline | tar -x -C <복원할 폴더>
```

---

## 반영 뒤 달라지는 것

**① `sbatch` 명령이 전부 바뀝니다.** 폴더가 끼어듭니다.

```
전   sbatch pipeline/40_run_ladder.sh --tag first
후   sbatch pipeline/03_train/shell/40_run_ladder.sh --tag first
```

러너 주석의 사용법도 같이 바뀌어 있으니 러너 안을 보면 현재 명령이 나옵니다.
폴더별 `README.md` 에도 적어 두었습니다.

**② 모든 스크립트가 `common/` 에 의존합니다.** 러너 53개가 제출 직전에
`common/paths.py` 존재를 확인하므로, `common/` 을 빠뜨리면 **작업이 조용히 실패하지
않고 즉시 멈춥니다.**

**③ `guide/` 기록의 옛 명령은 그대로 둡니다.** 당시 사실로 남겨둔 것이고, 현재 명령은
폴더별 `README.md` 가 가집니다.

**④ 굳힌 모델의 `provenance.json` 해시가 현재 트리와 맞지 않습니다.** 모델 자체는
영향이 없습니다. 굳힐 때의 코드가 필요하면 `74661ae` 에서 꺼내세요(10/12 일치). 안 맞는
2개는 정리와 무관하게 2026-11-06~11-11 사이에 수정된 것입니다. 자세한 것은
`../03_train/TRAIN_SETTINGS.md`.

## 보내지 않는 것

```
out/        862MB. 서버 쪽이 정본이다
logs/       서버 쪽이 정본이다
__pycache__ 재생성된다. rsync 에서 제외
.git/       로컬 기록
envs/       서버의 가상환경
```
