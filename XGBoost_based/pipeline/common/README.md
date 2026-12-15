# common/ — 경로 등록표와 공통 함수

파이프라인 스크립트들이 공유하는 것만 둡니다. **여기 있는 코드는 파이프라인 스크립트를
절대 부르지 않습니다.** 그래서 순환이 생기지 않습니다.

공유 코드는 두 곳에 있습니다.

| | 담는 것 |
|---|---|
| `common/` (여기) | 어느 프로젝트에나 통하는 밑바탕 — 경로 등록표, 입출력, 구조 파일 읽기, 평가 규칙 |
| [`../../src/`](../../src/README.md) | **이 파이프라인**의 여러 단계가 함께 쓰는 로직 — 입력 역할 판정, 행렬 규약, 등급 규칙, 학습 |

```
paths.py      어느 스크립트가 어느 폴더에 있는지 (등록표)
io.py         경로 보안과 파일 입출력          <- 아무것도 안 부른다
structure.py  CIF 읽기와 원자 행·좌표          <- io.py 만 부른다
evaluate.py   평가 규칙과 통계                 <- 아무것도 안 부른다
```

## paths.py — 경로 등록표

예전에는 스크립트가 `Path(__file__).with_name('05_audit_input_roles.py')` 처럼 **형제
파일**임을 전제했는데, 폴더로 나누면 그 전제가 깨집니다. 또 뒤 번호가 앞 번호를
`importlib` 로 통째로 불러 함수를 재사용했는데, 그 탓에 사슬이 15단계까지 길어졌습니다
(지금 공유분은 `common/` 과 `../../src/` 에 있고, 남은 연결은 진짜 단계 간 의존뿐입니다).

그래서 `REGISTRY` 한 곳에만 위치를 적고 나머지는 `locate(이름)` 으로 묻습니다.

| 함수 | 하는 일 |
|---|---|
| `locate(name)` | 스크립트 이름 → 절대 경로 |
| `relative(name)` | 스크립트 이름 → `pipeline/` 기준 상대 경로 |
| `folder_of(name)` | 앞 두 자리 번호 → 그 번호가 속한 폴더 |
| `runner_relative(sh)` | 러너 이름 → 상대 경로 (러너는 같은 번호 스크립트가 있는 단계 폴더의 `shell/` 안) |
| `load_common(name)` | `common/<이름>.py` 를 불러옵니다. 한 프로세스에 한 벌 |
| `load_src(name)` | `../../src/<이름>.py` 를 불러옵니다. 방식은 `load_common` 과 같습니다 |
| `verify()` | 등록표의 모든 경로에 파일이 있는지 확인 |

**폴더를 옮길 때 고치는 곳은 `REGISTRY` 뿐입니다.** 러너의 `script_path` 와 의존 목록은
`99_tools/sync_runners.py` 가 이 표에서 생성합니다 — 손으로 고치지 않습니다.

`paths.py` 는 불러올 때 `verify()` 가 돌아, 등록을 빼먹으면 **스크립트가 일을 시작하기
전에** 멈춥니다.

**새 스크립트를 넣는 절차**

1. `REGISTRY` 에 `'NN_x.py': '<폴더>/NN_x.py'` 추가
2. 그 스크립트에 부트스트랩 7줄을 넣고 형제 참조를 `_paths.locate(...)` 로
3. `python pipeline/99_tools/sync_runners.py --apply`
4. `python pipeline/99_tools/fingerprint.py --phase <N> --compare <N-1>`

## 각 스크립트가 common 을 쓰는 모습

```python
_paths = <부트스트랩으로 불러온 common/paths.py>
_io = _paths.load_common('io')
save_csv = _io.save_csv        # 원래 이 파일에 있던 이름을 그대로 남긴다
```

원래 자리에 **같은 이름의 호환 별칭**이 남아 있어, 부르는 쪽 코드는 한 글자도 바뀌지
않았습니다. `04.save_csv is io.save_csv` 가 참입니다.

## io.py — 경로 보안과 파일 입출력

| 이름 | 하는 일 | 원래 자리 |
|---|---|---|
| `ALLOWED_ROOT` | 쓰기 허용 루트. `SCORING_FUNCTION_ROOT` 로 덮어쓸 수 있다 | 03 |
| `checked_path` | 출력 경로가 허용 폴더 안이고 심볼릭 링크가 없는지 확인 | 03 |
| `safe_mkdir` | 허용 범위 안에만 디렉터리를 만든다 | 03 |
| `write_json` | 기존 파일을 덮어쓰지 않고 JSON 저장 | 03 |
| `write_csv` | 표를 UTF-8 CSV 로 저장 | 03 |
| `fingerprint` | 입력 파일의 경로·크기·수정 시각·해시 기록 | 03 |
| `encoded` | 복합 값을 CSV 의 JSON 문자열 열로 | 04 |
| `save_csv` | 오류 행에 열이 없어도 공통 헤더를 만들어 저장 | 04 |
| `read_bytes` | 상한 이하만 읽고, 읽는 동안 안 바뀌었는지 확인 | 05 |
| `j` | 복합 값을 JSON 문자열로 | 05 |

`helper` 는 `checked_path` 를 담은 묶음입니다 — `save_csv` 본문이 `helper.checked_path`
를 부르는데, 본문을 고치지 않기 위해 같은 이름을 common 안에 뒀습니다.

## structure.py — CIF 읽기와 원자 행·좌표

| 이름 | 하는 일 | 원래 자리 |
|---|---|---|
| `RESIDUE_FIELDS` · `WATER_NAMES` | 잔기 식별 열 이름 · 물 분자 이름 | 04 |
| `MAX_ATOMS` | CIF 원자 수 상한 (250,000) | 07 |
| `clean` | gemmi 의 두 종류 결측값을 null 로 정규화 | 04 |
| `rows` | CIF 범주를 읽으며 열 길이와 행 수 상한 확인 | 04 |
| `entity_kind` | 메타데이터가 지시하는 화학적 유형만 분류 | 04 |
| `finite_number` | 유효한 유한 실수만 반환 | 04 |
| `inspect_cif` | 좌표·식별자를 바꾸지 않고 한 CIF 의 구성 요약 | 04 |
| `load_atom_sets` | 05번 결과를 pose별 수용체·리간드 원자 집합으로 | 07 |
| `read_atoms` | CIF 를 재검증한 뒤 원자 표를 돌려준다 | 07 |
| `pick_coords` | 행 번호로 중원자 좌표와 잔기 키를 뽑는다 | 07 |

`audit`(= `rows`·`RESIDUE_FIELDS`·`finite_number`) 와 `roles`(= `read_bytes`) 는 옮겨온
본문이 쓰는 이름을 맞춘 묶음입니다.

## evaluate.py — 평가 규칙과 통계

| 이름 | 하는 일 | 원래 자리 |
|---|---|---|
| `RULES` · `RULE_B_MAX` · `HEADLINE_RULE` | 선택 규칙 이름 · 규칙 B 상한 · 주 보고 규칙 | 31·32 |
| `tie_key` | 동점을 결정적으로 깨되 생성 모델과 무관한 해시 키 | 28 |
| `normalized_lift` | 남아 있던 여백 중 몇 %를 잡았는가 | 28 |
| `rule_order` | 점수 내림차순에서 고를 위치를 순서대로 | 31 |
| `hits_from_order` | 한 정렬에서 규칙별·k별 성공 여부 | 32 |
| `mean_se` | 표본 평균과 평균의 표준오차 | 39 |
| `mcnemar_exact` | 짝지은 이항 정확검정 | 39 |
| `rate_block` | 성공률·lift·lift 의 표준오차를 한 번에 | 39 |

`combined`(= `rule_order`) 는 `hits_from_order` 본문이 쓰는 이름입니다.

## 옮기지 않은 것

| 이름 | 이유 |
|---|---|
| `checked_path` | 01·02·03 의 코드가 **셋 다 다르다**. 03 것만 옮겼다 |
| `safe_mkdir` | 02 와 03 의 본문은 같지만 그 안의 `checked_path` 가 다른 함수로 풀린다 |
| `write_json` | 02·03 의 시그니처가 다르다 (`(path, value)` vs `(path, data)`) |
| `random_topk` | 기본값이 `TOPK` 에 묶였는데 `TOPK` 가 프로젝트 안에서 **세 값**이다. 뒤에 `TOPK` 와 함께 [`../../src/matrix.py`](../../src/README.md) 로 갔다 |
| `make_xgb` | `graded.TOPK`(30번) 를 쓴다. common 이 30 을 부르면 순환이 된다 |
| `random_topk_success` | 09 ≡ 24, 10 ≡ 25 로 같은 코드가 두 쌍. 어느 쪽도 정답이 아니다 |
| `build_ranker` · `relevance_from_sc` | 29·30, 30·31 의 코드가 다르다. 30번 쪽만 `../../src/` 로 옮기고 갈라진 짝(29의 `build_ranker`, 31의 `relevance_from_sc`)은 제자리에 두었다 |

갈라진 구현을 하나로 합치는 것은 **로직 변경**이라 이번 정리에서 하지 않았습니다.
자세한 근거는 `99_tools/REGRESSION.md` 에 있습니다.
