# 회귀 검증 기록 — 폴더 정리가 로직을 바꾸지 않았음의 증명

> **경로 안내.** 2026-12 에 모델 학습·선별 산출물이 `out/models/<러너이름[_태그]>/` 한곳으로
> 모였습니다. 아래 본문에 나오는 `out/ladder/` · `out/final_model/` · `out/baseline/` ·
> `out/feature_selection/` · `out/reselect/` 는 **그때의 자리**입니다. 폴더 이름(번호 포함)은
> 그대로이므로 `out/models/` 아래에서 같은 이름으로 찾으면 됩니다.  
> 본문은 그때의 기록이므로 고치지 않습니다.

도구: `99_tools/fingerprint.py` · 산출물: `99_tools/fingerprint/phase<N>_*.json`

```
python pipeline/99_tools/fingerprint.py --phase 0
python pipeline/99_tools/fingerprint.py --phase 1 --compare 0
```

---

## 1. 왜 숫자 회귀가 아니라 지문인가

지시문의 회귀 셋은 세 가지였다.

| 기준 | 로컬에서 막히는 지점 |
|---|---|
| 40번 칸7 OOF k1 `+0.0494`, 칸12 `+0.0400` | **xgboost 없음.** `out/ladder/` 도 로컬에 없음 |
| 39번 B1 test k1 `+0.0382`, 자기 점검 13/13 | 같은 이유. `out/contrast/` 없음 |
| 44번 후보 `67` (42+25), 자기 점검 7/7 | `out/feature_matrix_all/44_run_integrate_v2_v2` 없음. 입력인 `out/consensus`·`out/validity` 도 없음 |

로컬 `out/` 은 2026-11-09 이전의 862MB 부분 스냅샷이다. 지시문이 대비한 "서버 결과 폴더를
기준으로 삼는다" 도 **그 폴더 자체가 로컬에 없어서** 성립하지 않는다. 세 기준 모두 실행도
대조도 불가능하다.

그래서 **"같은 숫자가 나온다"를 대신해 "함수 본문과 상수가 한 글자도 안 바뀌었다"를**
함수 단위로 증명한다. 숫자 회귀는 Phase 5 서버 반영 때로 남는다 (§5).

로컬 환경: Python 3.13.9 / numpy 2.2.6 · pandas 2.3.3 · pyarrow 24.0.0 · sklearn 1.9.0 ·
scipy 1.16.3 · rdkit 2026.03.2 · gemmi 0.7.5 / **xgboost 없음**. 전체는 `phase0_env.json`.

---

## 2. 네 가지 점검

| # | 점검 | 대상 | 무엇을 잡나 |
|---|---|---|---|
| 1 | **파일 지문** | 46파일 · 함수 387 · 클래스 1 · 상수 547 · 모듈변수 317 | 함수 본문의 docstring 뺀 AST 해시, 시그니처, 모듈 수준 대입 전부(대문자=상수, 그 밖=모듈변수). Phase 1·2·4 가 로직을 건드렸는지 |
| 2 | **이름공간 지문** | 46모듈 · 함수 항목 4,703 · 상수 항목 3,886 | 모듈을 실제로 `import` 해 **전이적으로 닿는** 모든 함수·상수. Phase 3 추출 후에도 같은 이름에 같은 AST 가 닿는지 = 호환 별칭까지 |
| 3 | **CLI 표면** | py 46 | `--help` 출력 해시와 옵션 목록. 옵션 이름·기본값·도움말 변화 |
| 4 | **러너 문법** | sh 52 | `bash -n` 통과 여부와 `pipeline/` 경로 참조 목록 |

**설계상 중요한 두 가지**

- **docstring 을 뺀다.** 그래서 Phase 4 의 주석·docstring 작업은 1·2번 지문을 움직이지
  않는다. 문서 작업과 로직 변경이 섞이지 않는다.
- **파일 이름으로 키잡는다** (폴더 경로가 아니다). 그래서 Phase 2 의 폴더 이동이 지문 차이로
  나타나지 않고, 경로 변화는 "로직 아님" 칸에 따로 집계된다.

**경로 상수의 처리** — `DEFAULT_ROLES` 처럼 절대 경로인 상수는 `<루트>` 이후만 적는다.
기계가 달라도(로컬 ↔ 서버) 같은 값이 나오게 하기 위함이다.

**Phase 1 을 설계하다 메운 빈틈** — 처음 판에서는 파일 지문이 **대문자 상수만** 기록했다.
그런데 Phase 1 이 고칠 경로 참조 44곳 중 **37곳이 `_support_path = ...` 같은 모듈 수준
소문자 대입**이다. 이름공간 지문은 그 값을 보므로 검증 자체는 됐지만, "의도한 37곳만
고쳤고 다른 모듈 수준 대입은 안 건드렸다"를 파일 단위로 보일 수 없었다. 그래서 모듈 수준
대입을 **전부**(`AnnAssign`·`AugAssign` 포함) 기록하도록 고치고 기준을 다시 떴다.
포착된 모듈변수 317개 중 37개가 `with_name` 을 품고 있다 — 이게 Phase 1 의 편집 목록이다.

---

## 3. 도구 자체 검증 (2026-11-11, Phase 0)

지문이 **결정적이고, 변화를 실제로 잡고, 되돌리면 되돌아오는지** 를 확인했다.
세 가지 다 통과하지 않으면 이 도구로 아무것도 증명할 수 없다.

| 검증 | 방법 | 결과 |
|---|---|---|
| **결정성** | 같은 트리에서 지문을 두 번 떠서 비교 (`phase0` vs `phase0b`) | 4종 모두 **차이 0건**, 종료코드 0. 모듈변수를 넣어 보강한 뒤 다시 확인해도 0건 |
| **반대 대조** | `09_label_exploration.py` 의 `THRESHOLD 2.0 -> 2.5`, `TOPK 5 -> 7` 로 일부러 고치고 비교 | **차이 5건 검출**, 종료코드 2 |
| **복구** | `git checkout` 으로 되돌린 뒤 다시 비교 (`phase0d`) | sha256 원본과 **바이트 일치**, 4종 모두 차이 0건 |

반대 대조에서 **파급 효과까지 잡혔다**: 상수 2개를 고쳤는데 이름공간 지문이
`random_topk_success(n_label, n_near_native, k=5)` 의 기본값이 `k=7` 로 바뀐 것을 함께
잡아냈다 (`TOPK` 이 기본값으로 쓰이고 있었다). 상수 하나가 조용히 함수 기본값을 바꾸는
종류의 사고를 이 지문이 본다는 뜻이다.

> 검증용 `phase0b`·`phase0c`·`phase0d` 산출물은 기록만 남기고 삭제했다.

---

## 4. Phase 별 결과

### Phase 0 — 기준 (2026-11-11)

**이 Phase 는 `pipeline/` 의 기존 99개 파일을 한 글자도 고치지 않았다.** 새로 만든 것만 있다.

| 산출물 | 크기 | sha256 앞 16 |
|---|---|---|
| `phase0_files.json` | 107,192 B | `4ba81f8eda9d089f` |
| `phase0_namespace.json` | 1,016,593 B | `52c3e37aebc78b28` |
| `phase0_cli.json` | 11,973 B | `200966806ad7e2eb` |
| `phase0_runners.json` | 12,559 B | `0940bab71be2201f` |
| `phase0_env.json` | 512 B | (생성시각이 들어가므로 비교 대상이 아니다) |
| `phase0_sha256.txt` | 9,080 B | `576fe732e8c30a24` |

기준 상태: 스크립트 46 · 러너 52 · `bash -n` 52/52 정상 · `--help` 46/46 정상 ·
import 46/46 성공.

| Phase | 날짜 | 파일 지문 | 이름공간 | CLI | 러너 | 판정 |
|---|---|---|---|---|---|---|
| 0 기준 | 11-11 | — | — | — | 52/52 정상 | 기준 |
| 1 경로 등록표 | 11-11 | 변경 45 · 삭제 0 | 변경 35(실체 2) · 삭제 0 | **차이 0** | **차이 0** | 통과 |
| 1b 46번 편입 | 11-11 | 새 파일 1 · 변경 1(REGISTRY) | **변경 0** | 차이 0 | 차이 0 | 통과 |
| 2 폴더 이동 | 11-11 | **변경 1**(REGISTRY만) | 함수 변경 0 · 상수 413 전부 "같은 파일·새 폴더" | **차이 0** | 이동 53 · 참조 53 · 53/53 정상 | 통과 |
| 3 common 추출 | 11-11 | 원본에서 함수 26 제거 · 별칭 33 추가 | **AST 변경 0 · 상수값 변경 0 · 닿지 못하는 이름 0** | **차이 0** | 차이 0 · 53/53 정상 | 통과 |
| 4 문서·주석 | 11-11 | **차이 0** | **차이 0** | 1건 (01번 `--help`, 옵션 불변) | 차이 0 · 53/53 정상 | 통과 |

### Phase 4 — 문서·주석 (2026-11-11)

**파일 지문 0 · 이름공간 지문 0.** 설계대로다 — 지문이 docstring 을 빼고 주석을 아예 안
보기 때문에, 문서 작업은 로직 지문을 움직이지 않는다. 이 Phase 는 **지문으로 검증되지
않는 작업**이라는 뜻이기도 하다(움직이면 안 되는 것이 안 움직였음만 확인된다).

**CLI 차이 1건** — `01_pilot_contacts.py` 의 `--help` 해시가 바뀌었다. 옵션 목록은
`--files --help --source-root` 로 **동일**하다. 원인은 `ArgumentParser(description=__doc__)`
라서 모듈 docstring 이 `--help` 에 그대로 나오기 때문이고, 그 docstring 을 한국어로
번역한 결과다. 의도한 변화다.

**영어 주석 전수 점검 결과** — 처음 집계한 56줄 중 실제 영어 **산문**은 `01번` 하나뿐이었다.

| 분류 | 처리 |
|---|---|
| `01_pilot_contacts.py` 모듈 docstring 6줄 + 173행 주석 | **한국어로 번역** |
| `sbatch ... --max-systems 20 ...` 같은 명령 이어지는 줄 | 명령이라 그대로 |
| `val_angle_viol_frac / val_aromatic_flat_max / ...` 같은 feature 이름 나열 | 식별자라 그대로 |
| `model.json feature_order.json spec.json ...` 출력 파일명 나열 | 식별자라 그대로 |
| `(linear < xgb_small < xgb_mono < xgb)` | 사다리 칸 이름이라 그대로 |

01번의 docstring 은 `Keep this script in Scoring_Function/pipeline/` 이라고 적고 있었는데
Phase 2 로 `pipeline/01_feature_generation/` 으로 옮겨져 **이미 틀린 문장**이었다. 번역하면서
현재 위치로 고쳤다.

**손대지 않은 것** — `01_pilot_contacts.py` 의 `raise ValueError('Non-finite coordinates.')`
는 영어이지만 **오류 메시지 문자열**이다. 고치면 함수 AST 가 바뀌고 실행 출력이 달라져
"문서·주석만 바꾼다" 를 벗어난다. 같은 이유로 01번 `feature_definitions()` 의 영어 정의
문구도 그대로 뒀다(그 문구가 `feature_spec.json` 출력에 들어간다). 07번에 같은 13개
feature 의 한국어 정의가 있다.

**docstring 첫 단락 3문장 이내** — 전수 검사했더니 **47/47 이 이미 만족**했다. 고칠 것이
없어 손대지 않았다.

**낸 문서**

```
pipeline/README.md                             전체 색인·흐름·코드 규칙
common/README.md                               등록표·공통 함수·새 스크립트 넣는 절차
00_dataset/README.md                           00~07 · 99_tools 폴더별 README 9개
01_feature_generation/README.md                   (각각 스크립트 표: 번호·역할·출력·러너)
02_feature_selection/README.md
03_train/README.md
04_validation/README.md
05_test/README.md
06_handout/README.md                           굳힌 모델을 받은 사람이 쓰는 법
07_benchmark/README.md
99_tools/README.md
01_feature_generation/FEATURES.md              feature 97개 이름·정의·주는 정보
03_train/TRAIN_SETTINGS.md                     목적함수·등급·트리·시드·단조와 근거
04_validation/VALIDATION.md                    분할·폴드·k·경계·대조군·누수 감사
```

`02_feature_selection/SELECTION_RULES.md` 와 `07_benchmark/BENCHMARK.md` 는 **쓰지 않았다** —
45번·39번 결과가 로컬에 없다. 두 폴더 README 와 `pipeline/README.md` 에 미작성임을
적어 두었다.

### 굳힌 모델의 추적 기록이 끊긴 것 (Phase 1~3 의 부수 결과)

`out/final_model/37_run_freeze_v2/provenance.json` 은 굳힐 때의 `script_sha256` 와 체인
11개 파일의 `support_sha256` 를 담고 있다. **정리로 그 파일들 내용이 바뀌어 12개 전부가
현재 트리와 다르다.**

| 기준 | 일치 |
|---|---|
| 현재 트리 (Phase 4 이후) | **0 / 12** |
| 커밋 `74661ae` (정리 전 원본) | **10 / 12** |

굳힌 모델 자체는 영향이 없다 — 저장된 JSON 이고 가중치도 열 순서도 그대로다. 굳힐 때의
코드가 필요하면 `74661ae` 에서 꺼내면 된다.

**안 맞는 2개는 정리 때문이 아니다.** `32_feature_selection.py` 와
`03_select_representative_systems.py` 는 `74661ae` 에서도 어긋난다 — 모델을 굳힌
2026-11-06 과 원본 커밋 2026-11-11 사이에 그 둘이 수정됐다. 정리 전부터 이미 끊겨
있었다는 뜻이다.

이 내용은 `03_train/TRAIN_SETTINGS.md` 와 `06_handout/README.md` 에도 적어 두었다.

### Phase 3 — common 추출 (2026-11-11)

새 모듈 3개. `io.py` 132줄 · `structure.py` 334줄 · `evaluate.py` 138줄.
원본 10개 파일은 **+94 / −468 (순 −374줄)**.

| 모듈 | 옮긴 것 | 어디서 |
|---|---|---|
| `common/io.py` | `ALLOWED_ROOT` `checked_path` `safe_mkdir` `write_json` `write_csv` `fingerprint` `encoded` `read_bytes` `j` `save_csv` | 03·04·05 |
| `common/structure.py` | `RESIDUE_FIELDS` `WATER_NAMES` `MAX_ATOMS` `clean` `rows` `entity_kind` `finite_number` `inspect_cif` `load_atom_sets` `read_atoms` `pick_coords` | 04·07 |
| `common/evaluate.py` | `RULE_B_MAX` `RULES` `HEADLINE_RULE` `tie_key` `normalized_lift` `rule_order` `hits_from_order` `mean_se` `mcnemar_exact` `rate_block` | 28·31·32·39 |

**31항목 · 별칭 33곳 / 10파일.** 최상위 함수 403 → 402 인데 이게 정확히 맞는 숫자다 —
원본에서 **26개** 제거(`tie_key` 가 10·25·28 **세 곳**에서), common 에 **24개** 추가,
`paths.load_common` +1. **같은 코드 세 벌이 한 벌이 됐다.**

**본문을 한 글자도 바꾸지 않은 방법**

소스 줄을 그대로 잘라 옮겼다(`99_tools/extract_common.py`). 문제는 옮기는 함수 일부가
`helper.checked_path` · `audit.rows` · `roles.read_bytes` · `combined.rule_order` 처럼
**다른 스크립트 모듈을 통해** 부른다는 점이었다. 본문을 `_io.read_bytes` 로 고치면 AST 가
바뀌어 불변을 증명할 수 없다. 그래서 common 안에 **같은 이름의 `SimpleNamespace`** 를 두고
필요한 속성만 묶었다. 본문은 그대로 `roles.read_bytes(...)` 를 부르고, 그 `roles` 가
common 안의 묶음을 가리킨다.

```
io.helper.checked_path      is io.checked_path   True
structure.audit.rows        is structure.rows    True
structure.roles.read_bytes  is io.read_bytes     True
evaluate.combined.rule_order is evaluate.rule_order True
```

**순환이 없다** — `io.py` 는 아무것도 부르지 않고, `structure.py` 는 `io.py` 만, `evaluate.py` 는
아무것도 부르지 않는다. common 은 파이프라인 스크립트를 절대 부르지 않는다. 그래서 03번이
`io.py` 를 써도 순환이 생기지 않는다.

**한 프로세스에 한 벌** — 스크립트마다 `paths.py` 를 따로 불러오므로, `load_common` 이
`sys.modules['scoring_common_<이름>']` 에 등록해 공통 모듈이 한 벌만 되게 했다. 그래서
사슬 어디서 불러도 **같은 함수 객체**다.

```
03.checked_path is io.checked_path          True
04.inspect_cif  is structure.inspect_cif    True
07.read_atoms   is structure.read_atoms     True
28.tie_key is 10.tie_key is 25.tie_key      True
01.checked_path is io.checked_path          False   <- 건드리지 않은 것
02.safe_mkdir   is io.safe_mkdir            False   <- 건드리지 않은 것
```

**회귀 판정 (phase2 대비)**

| 검사 | 결과 |
|---|---|
| 같은 이름인데 **AST 가 달라진 함수** | **0** |
| 시그니처만 달라진 함수 | **0** |
| 닿지 못하게 된 이름 | **0** |
| **값이 달라진 상수** | **0** |
| AST 동일 · 정의 파일만 이동 | 1,389 (추출의 정상 모습) |
| CLI 표면 | **차이 0** (47/47 정상) |
| 러너 | 차이 0 · `bash -n` **53/53** |

지문 도구의 머리글 숫자(`차이 6725건`)는 **판정이 아니다** — 별칭·새 모듈이 전부 "추가" 로
세어진다. 판정은 위 네 줄이다.

### 옮기지 않은 것과 이유

| 이름 | 이유 |
|---|---|
| `checked_path` | 01·02·03 의 코드가 **셋 다 다르다**. 03 것만 옮기고 01·02 는 그대로 |
| `safe_mkdir` | 02 와 03 의 **본문은 같지만** 그 안의 `checked_path` 가 서로 다른 함수로 풀린다. AST 동일만으로는 부족하고 **부르는 대상까지 같아야** 한다 |
| `write_json` | 02·03 의 시그니처가 다르다 (`(path, value)` vs `(path, data)`) |
| `random_topk` | 기본값이 `TOPK` 에 묶여 있고 `TOPK` 가 프로젝트 안에서 **세 값**이다 (09·10·24·25·28 은 `5`, 39·40·45 는 `(1, 3, 5)`, 29·30 은 28 의 별칭) |
| `make_xgb` | `graded.TOPK`(30번 모듈)를 쓴다. common 이 30 을 부르면 `30 → 29 → 28 → 05 → 04 → 03 → common/io` 로 **순환**이 된다. 외부 사용도 없다 |
| `random_topk_success` | 09 ≡ 24, 10 ≡ 25 로 **같은 코드가 두 쌍**이다. 어느 쪽도 정답이 아니어서 common 에 두 이름을 만들지 않았다 |
| `build_ranker` | 29·30 의 코드가 다르다 |
| `relevance_from_sc` | 30·31 의 코드가 다르다. 사슬이 31→30 이라 32~45 는 31 의 것을 본다 |

`learners.py` 는 **만들지 않았다.** 유일한 입주자였던 `make_xgb` 가 위 이유로 못 들어온다.

### Phase 1b — 46번 편입 (2026-11-11)

다른 채팅이 만든 `46_toolcheck.py`(42·43 추출의 표준 도구 대조)를 Phase 1 과 같은 절차로
넣었다. `REGISTRY` 47개, `with_name` 2곳(41·42) 치환, 부트스트랩 7줄.

`paths.py` 에 `folder_of`·`runner_relative` 를 더했다. 러너는 같은 번호 스크립트와 같은
폴더에 두므로 **번호로 폴더를 찾는다** — 러너용 표를 따로 두지 않아 새 러너가 생겨도 고칠
곳이 없다. 러너 53개 전부 해석 확인.

**기존 46개 스크립트에 대한 영향 0** — 이름공간 변경 0, 삭제 0.

### Phase 2 — 폴더 이동 (2026-11-11)

`git mv` 101개 (`.py` 47 + `.sh` 53 + `44_PREP.md`). 빈 `feature_generation/` 제거.
`REGISTRY` 값 갱신. 러너는 `99_tools/sync_runners.py` 가 등록표에서 다시 썼다.

| 폴더 | py | sh | | 폴더 | py | sh |
|---|---|---|---|---|---|---|
| `common/` | 1 | — | | `03_train/` | 6 | 6 |
| `00_dataset/` | 8 | 9 | | `04_validation/` | 2 | 2 |
| `01_feature_generation/` | 23 | 29 | | `05_test/` | 1 | 1 |
| `02_feature_selection/` | 5 | 5 | | `06_handout/` | 0 | 0 |
| `07_benchmark/` | 1 | 1 | | `99_tools/` | 1 + 도구 2 | — |

**결과 — Phase 1 이 값어치를 한 지점**

| 지문 | 결과 |
|---|---|
| 파일 지문 · 내용 바뀐 파일 | **1개** (`common/paths.py` 의 `REGISTRY` 상수만) |
| 이름공간 · 함수 변경 | **0** |
| 이름공간 · 삭제 / 추가 | **0 / 0** |
| 이름공간 · 상수 변경 | 413 — **전부 "같은 파일 이름, 새 폴더"**. 그 밖 **0** |
| CLI | **차이 0** |
| 러너 | 경로 이동 53 · 참조 변경 53 · `bash -n` **53/53 정상** |
| git | `.py` 47개가 **R100 (바이트 동일 순수 이름변경)** |

Phase 1 에서 상수 변경이 **0이어야** 했고 Phase 2 에서는 **413 전부가 "같은 파일·새 폴더"
여야** 한다 — 기준이 뒤집힌다. 파일이 옮겨졌으니 해석된 경로는 바뀌는 게 맞고, 바뀐 값이
같은 파일을 가리키는지가 유일한 질문이다.

`.py` 를 한 줄도 고치지 않고 폴더를 옮길 수 있었던 이유는 Phase 1 의 부트스트랩이
`common/paths.py` 를 **위로 올라가며** 찾기 때문이다. 깊이에 무관하므로 고칠 것이 없었다.

**러너 재작성 — 건드린 것과 건드리지 않은 것**

`sync_runners.py` 가 고친 것은 네 가지뿐이다: `script_path=`, 구체 경로(`pipeline/NN_x.py`
· `.sh`, 주석의 `sbatch` 사용법 포함), `pipeline/$VAR` 를 먹이는 `for` 루프의 의존 목록,
그리고 `script_path=` 뒤에 넣은 `common/paths.py` 존재 확인.

| 바뀐 줄 (53개 전수) | 수 |
|---|---|
| `pipeline/` 을 품은 줄 | 126 |
| 의존 목록 줄 (등록표에서 생성한 그 목록) | 100 |
| **`pipeline/` 없고 목록도 아닌 줄** | **0** |

`#SBATCH` 는 세 겹으로 막았다. (1) 53개의 `#SBATCH` 줄 중 `pipeline/` 을 품은 줄이 0개라
정규식이 닿을 수 없다. (2) `#SBATCH` 로 시작하는 줄은 읽지 않고 통과시킨다. (3) 처리 전후
`#SBATCH` 목록을 비교해 다르면 예외를 내고 멈춘다. **53/53 무변경**이고 `git diff` 에도
`±#SBATCH` 가 한 줄도 없다. `--chdir` 은 프로젝트 루트, `--output`·`--error` 는 `logs/` 그대로다.

`pipeline/` 과 무관한 `for` 루프는 설계로 보호했다 — 40번의 `for name in 37_run_freeze_v2
37_run_freeze_v1` 은 본문이 `out/final_model/$name` 을 보므로 한 글자도 안 바뀐다.

**추가 확인**

```
러너가 가리키는 pipeline/ 경로 423개 전부 존재 (없는 것 0)
등록표 확인 블록 53/53 삽입  (이전 0/53 -> 서버에 common/ 을 빠뜨리면 제출 즉시 멈춘다)
sync_runners.py 를 두 번 돌려도 변화 0 (등록표에서 매번 다시 만들므로 멱등)
```

### Phase 1 — 경로 등록표 (2026-11-11)

새 파일 `common/paths.py` 하나. 스크립트 43개 수정 (+438 / −45). **러너 52개는 안 건드렸다.**

`Path(__file__).with_name('NN_x.py')` 45곳을 `_paths.locate('NN_x.py')` 로 바꿨다
(모듈 수준 37 + 함수 안 7 + 41번의 `PIPELINE_DIR / name` 1). 각 파일에 `common/paths.py`
를 **위로 올라가며 찾는** 부트스트랩 7줄이 들어갔다 — 폴더 깊이가 바뀌어도 이 블록은
Phase 2 에서 고치지 않는다.

식별자는 `_paths` 다. `paths` 는 01·04·30·37·44 에서 **함수 내 지역변수로 이미 쓰여서**
그 함수 안에서 모듈이 가려지고 `paths.locate` 가 깨진다.

| 지문 | 결과 | 읽는 법 |
|---|---|---|
| 파일 · 삭제 | **0** | 사라진 함수·상수 없음 |
| 파일 · 추가 | 129 | 43파일 × (`_paths_file`·`_paths_spec`·`_paths`). 전부 `_paths` 관련 |
| 파일 · 모듈변수 변경 | **37** | 의도한 경로 참조 전부. `with_name(...)` → `locate(...)` 외의 변경 없음 |
| 파일 · 함수 변경 | **8** | 19·20·21·22·23·27·41 의 `_load` 7개 + 19 의 `run`(`support_sha256` 내포 표현) |
| 파일 · 상수 변경 | **0** | |
| 이름공간 · 상수 변경 | **0** | ★ `_support_path` 등 **해석된 경로가 전부 그대로**. 치환이 옳다는 핵심 증거 |
| 이름공간 · 삭제 | **0** | |
| 이름공간 · 함수 변경 | 35 | **서로 다른 함수는 2개**(`_load`, `19.run`). 사슬마다 반복 집계된 것 |
| CLI | **차이 0** | 46/46 정상 |
| 러너 | **차이 0** | 52/52 `bash -n` 정상 |

**예고가 틀린 곳 둘.** (1) 함수 변경을 7로 예고했는데 8이다 — 41번의 `_load` 를 "41번 1곳"
으로 따로 세고 함수 변경에는 안 넣었다. (2) 이름공간 추가를 43으로 예고했는데 2,447이다 —
이름공간을 **전이적으로** 걷기 때문에 사슬마다 `_paths.*` 가 반복돼 곱해진다. 둘 다
집계 방식의 오산이고 로직 변화가 아니다. 이걸 지우려고 도구를 고치지는 않았다 —
결과를 보고 측정 기준을 바꾸는 일이기 때문이다(코드 규칙 3).

**덤으로 드러난 것** — 41번의 `_load` 는 전까지 AST 해시가 `e4c48e0abe59f686` 로 혼자
달랐다(`PIPELINE_DIR / name` 을 썼다). 치환 후 7개 loader 가 모두 `5ecb921aa903dbaa` 로
같아졌다. 같은 일을 하는 코드가 한 형태로 모였다.

**런타임 확인** (지문과 별도로 실제로 불러서 본 것)

```
45 -> 40 -> 39 -> ... -> 03   사슬 끝까지 연결
07.helper / 07.audit / 07.roles -> 03 / 04 / 05   창고 별칭 살아 있음 (Phase 3 대상)
19 의 support 6개 locate 해석   전부 존재
41 -> 20 -> 19   상위 폴더 모듈 호출 유지
24 의 _support_path / _index_path   05 / 02 로 각각 해석
```

**Phase 2 로 넘길 것** — 러너의 의존 검사 목록에 `common/paths.py` 가 없다(현재 0/52).
이제 모든 스크립트가 이 파일에 의존하므로, 등록표에서 러너를 생성할 때 의존 목록에
넣어야 한다. 서버 반영 때 `common/` 을 빠뜨리면 전부 멈춘다.

---

## 5. 이 도구가 증명하지 못하는 것

- **숫자는 재현하지 못한다.** 40번 `+0.0494`, 39번 `+0.0382`, 44번 후보 `67` 은 이 기계에서
  나올 수 없다 (§1). 지문은 "로직이 같다"를 보이지만 "같은 숫자가 나온다"를 보이지 않는다.
- **런타임 동작 중 분기는 보지 않는다.** AST 가 같으면 같은 코드지만, 읽는 입력 파일이
  달라지면 결과는 달라질 수 있다. 다만 이번 정리는 `out/` 경로를 건드리지 않는다 —
  출력 폴더 이름은 `OUT_NAME = '19_run_combined_extractor'` 같은 **문자열 상수**이고
  상수는 지문이 보고 있다.
- **서버 트리와의 일치는 별도 확인이 필요하다.** Phase 5 에서 이 도구를 서버에도 올려
  같은 지문을 뜨면 올라간 트리가 로컬에서 검증한 트리와 같은지 확인된다. 그 다음에
  40·39·44 를 실제로 돌려 위 세 숫자로 완전 회귀한다.
