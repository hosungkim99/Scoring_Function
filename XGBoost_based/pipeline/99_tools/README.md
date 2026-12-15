# 99_tools/ — 파이프라인 단계가 아닌 도구

파이프라인을 **돌리는** 코드가 아니라 파이프라인을 **점검·정리하는** 코드입니다.
번호가 붙은 것(`99_`)만 단계 스크립트 취급이고 나머지는 번호가 없습니다.

| 파일 | 하는 일 |
|---|---|
| `99_diag_mapping_hang.py` | A6c 샤드 hang 의 원인을 **조회만** 합니다 (읽기 전용, 아무것도 저장하지 않음) |
| `99_run_fingerprint.sh` | 지문을 뜨거나 비교하는 러너. `XGBoost_based/` 에서 제출합니다 |
| `fingerprint.py` | 회귀 지문. 정리가 로직을 바꾸지 않았음을 함수 단위로 증명 |
| `sync_runners.py` | 러너 58개의 경로 참조를 `common/paths.py` 의 등록표에서 다시 씀 |
| `extract_common.py` | 공통 함수를 `common/` 으로 옮기고 원래 자리에 호환 별칭을 남김 (Phase 3 일회성) |
| `REGRESSION.md` | 회귀 검증 기록. Phase 별 결과와 판정 |
| `fingerprint/` | Phase 별 지문 (`phase<N>_{files,namespace,cli,runners,env}.json`). **깃에 올리지 않습니다** — 아래 참고 |

## 자주 쓰는 것

폴더를 옮기거나 새 스크립트를 넣은 뒤:

```bash
python pipeline/99_tools/sync_runners.py --apply
```

로직이 바뀌지 않았는지 확인:

```bash
python pipeline/99_tools/fingerprint.py --phase 4 --compare 3
```

적용 전에 먼저 보기 (어느 도구든 `--dry-run` 을 지원합니다):

```bash
python pipeline/99_tools/sync_runners.py --dry-run --only 40_run_ladder.sh
```

## fingerprint.py 가 보는 네 가지

| # | 지문 | 무엇을 잡나 |
|---|---|---|
| 1 | 파일 | 함수 본문의 **docstring 뺀 AST 해시** + 시그니처 + 모듈 수준 대입 전부 |
| 2 | 이름공간 | 모듈을 **실제로 import** 해 전이적으로 닿는 함수·상수 전부 |
| 3 | CLI | `--help` 출력 해시와 옵션 목록 |
| 4 | 러너 | `bash -n` 통과 여부와 `pipeline/` 경로 참조 목록 |

**docstring 을 빼기 때문에 문서·주석 작업은 1·2번 지문을 움직이지 않습니다.**  
**파일 이름으로 키잡기 때문에** 폴더를 옮겨도 지문 차이로 나타나지 않습니다.

도구 자체 검증 3건(결정성·반대 대조·복구)과 Phase 별 판정은 `REGRESSION.md` 에 있습니다.

### `fingerprint/` 를 깃에 올리지 않는 이유

지문 JSON 은 각 스크립트의 **모듈 상수를 통째로** 담습니다. 그래서 그 지문을 뜬 시점의
경로가 값으로 들어 있고, 6 Phase 분을 합치면 12 MB 입니다. 지난 실행의 사실 기록이라
고치지 않고 대신 올리지 않습니다 — `out/` 과 같은 취급입니다.  
**판정 자체는 `REGRESSION.md` 에 글로 남아 있습니다.** 지문이 필요하면 직접 뜨면 됩니다:

```bash
cd XGBoost_based
sbatch pipeline/99_tools/shell/99_run_fingerprint.sh --phase 0
```

## 서버에서도 쓸 수 있다

`fingerprint.py` 를 서버에 올려 같은 지문을 뜨면 **올라간 트리가 로컬에서 검증한 트리와
같은지** 확인됩니다. 숫자 회귀(40번 `+0.0494` 등)는 로컬에서 불가능해 서버 반영 때
남겨 둔 몫입니다 — 그 전에 트리 일치를 먼저 확인하는 게 순서입니다.
