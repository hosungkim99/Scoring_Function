# 05번: 입력 구성과 구조 대응 점검

## 목적과 범위

4,603개 시스템의 현재 manifest와 생성 input.json을 읽어 입력의 단백질·리간드 인스턴스를 기록합니다. 이어 03번에서 선정한 40개 시스템 × 네 모델 = 160개 CIF를 읽어 체인 ID와 서열 또는 원소 조성의 대응 근거를 기록합니다.

전체 460,300개 구조의 feature 추출, 화학적 원자 대응, GT 라벨 분석은 수행하지 않습니다. 현재 저장된 input.json이 실행 당시 최종 모델 입력이라는 사실도 증명하지 않습니다. inputs_runtime.json은 분자 정의 대신 MSA 등의 기록인 사례가 확인되어 이번 대응 근거로 사용하지 않습니다.

## 배치와 실행

추가할 파일:

- `05_audit_input_roles.py`
- `05_run_audit_input_roles.sh`

두 파일을 아래 폴더에 저장합니다.

```text
<프로젝트 루트>/XGBoost_based/pipeline
```

기존 파일은 삭제하거나 교체하지 않습니다. 같은 폴더의 `03_select_representative_systems.py`와 `04_audit_selected_structures.py`를 가져와 읽기 및 경로 보호 함수를 재사용합니다. 이 파일들의 main 작업을 재실행하는 것은 아닙니다.

이미 존재하는 logs 폴더를 사용하는 제출 명령:

```bash
sbatch <프로젝트 루트>/XGBoost_based/pipeline/00_dataset/shell/05_run_audit_input_roles.sh
```

공유 vina_gpu 환경의 Python을 절대 경로로 사용합니다. 설치 명령, GPU 요청, 명시적 메모리 요청은 없습니다. normal partition, CPU 하나, 최대 한 시간으로 제출합니다.

## 사용하는 기존 결과

전체 pose 목록:

```text
<프로젝트 루트>/XGBoost_based/out/pose_index/20261019T054512Z_74cd3e83
```

선정 목록:

```text
<프로젝트 루트>/XGBoost_based/out/representative_systems/03_run_select_representative_systems
```

기존 결과를 이동하지 않습니다. 04번 결과를 덮어쓰지 않으며, 05번은 서열과 원자 집합의 대응을 기록하기 위해 선정 CIF를 다시 읽습니다.

## 쓰기 제한

모든 결과와 임시·캐시 폴더는 다음 위치에만 생성합니다.

```text
<프로젝트 루트>/XGBoost_based/out/input_roles/05_run_audit_input_roles
```

사용자 경로 밖의 쓰기와 출력 경로의 심볼릭 링크를 거부합니다. 기존 출력 폴더가 있으면 덮어쓰지 않고 중단합니다. 실패 후에는 폴더를 임의로 삭제하거나 반복 제출하지 말고 먼저 로그를 확인합니다. 원본 CIF 좌표, manifest, 입력 JSON, 기존 결과, 공유 환경은 수정하지 않습니다.

## 분류 규칙

### 입력 항목

AF3 dialect의 sequences에서 protein, ligand, dna, rna를 구분합니다. ID가 문자열이면 하나의 인스턴스로, 문자열 목록이면 목록의 ID마다 인스턴스로 기록합니다. ID 중복, 알 수 없는 형식, 별도 count/copies 필드는 의미를 추측하지 않고 오류로 기록합니다. 입력 버전과 최상위 키도 보존합니다.

manifest 복사본 수와 입력 ligand 인스턴스 수를 비교합니다. 여러 리간드 종류가 있으면 총합 비교이므로 종류별 동일성이나 복사본 정책이 검증됐다는 뜻이 아닙니다. 복수 리간드 입력은 별도 검토 대상으로 표시합니다.

SMILES는 RDKit으로 읽어 중원자 수, 원소별 수, 연결 성분 수를 얻습니다. 입력의 화학 그래프를 읽었다는 뜻일 뿐, CIF 원자에 결합 차수·전하·입체화학을 배정한 것은 아닙니다. CCD만 제공된 경우에는 외부 다운로드나 임의 SMILES 대체 없이 조성 미확정으로 기록합니다.

### 역할 검토 후보

- 30잔기 이하의 protein 입력: `short_protein_role_review`. 길이 30은 후보를 넓게 찾는 공학적 기본값이며 생물학적 경계가 아닙니다. 자동 삭제·리간드 판정 기준도 아닙니다.
- 리간드 description의 하이픈으로 구분한 잔기 이름 수가 단백질 서열 길이와 같고, 알려진 위치가 적어도 세 개이며 그 위치들이 모두 일치: `protein_ligand_sequence_overlap_candidate`.
- 위 비교는 표준 아미노산과 검토용 대응 TPO→T, SEP→S, PTR→Y, MSE→M을 사용합니다. 미지 위치는 비교에서 제외합니다. 화학적 동일성 판정이 아니며 다른 형태의 중복을 놓칠 수 있습니다.
- 입력 protein에 modifications가 있으면 별도 검토 대상으로 남깁니다.

이 규칙은 후보 발견용입니다. 표시가 없다고 생물학적 역할이 완전히 검증된 것은 아닙니다. 표시된 체인은 이번 단계에서 삭제하지 않습니다.

### 입력–출력 대응

| 상태 | 의미 |
|---|---|
| id_sequence_consistent | label 체인 ID와 관찰된 잔기 서열이 입력 protein과 일치 |
| id_composition_consistent | label 체인 ID와 중원자 원소 조성이 입력 ligand와 일치 |
| unique_candidate_id_unconfirmed | 내용이 맞는 후보는 하나지만 ID 대응이 확인되지 않음 |
| ambiguous_candidates | 내용이 맞는 후보가 여러 개 |
| id_found_content_unconfirmed | 같은 ID는 있지만 서열·조성 일치가 확인되지 않음 |
| no_supported_candidate | 현재 규칙으로 뒷받침되는 후보 없음 |
| ambiguous_reused_output_chain | 여러 입력에 같은 출력 체인이 배정되어 확정하지 않음 |

단백질 서열은 CIF에 관찰된 잔기의 표준 아미노산 이름으로 구성하고 나머지는 X로 기록합니다. 이 비교는 정렬이나 원자 단위 화학 검증이 아닙니다. 변형·누락 잔기, 체인 이름 변경은 미확정으로 남을 수 있습니다.

리간드는 현재 비폴리머 체인 그룹에 대해 비교합니다. 여러 잔기 또는 폴리머로 표현된 리간드는 자동으로 확정하지 않습니다. H/D는 중원자 조성에서 제외합니다. 수소를 삭제하거나 원본 좌표를 변경하는 동작은 아닙니다.

화학적 분자 경계까지 확인하지 않으므로 `observed_ligand_copies`는 빈 값입니다. 대신 `matched_ligand_chain_groups`와 `observed_nonpolymer_residue_groups`를 기록합니다. 빈 값은 0이 아닙니다.

### 좌표 기반 계산 후보 상태

- `eligible_after_policy_review`: 현재 규칙상 ID·서열/조성이 일치하고 별도 보류 사유가 없는 경우. 정책 검토 후 좌표 기반 계산에 사용할 후보라는 뜻입니다. 좋은 pose, 완전한 수용체 역할 검증, 화학 구조 검증 완료를 뜻하지 않습니다.
- `hold`: 입력–출력 대응, 짧은 단백질의 역할, 복수 리간드 집계, 출력의 추가 성분, 연결 정보, 좌표·원자 식별자 등의 확인이 필요합니다. 시스템이나 pose를 삭제하지 않습니다.

manifest 복사본 수 불일치 자체는 별도 입력 이력 문제로 기록하며 좌표 기반 계산의 자동 보류 사유로 사용하지 않습니다. 명시적 결합 표 부재와 OF3 잔기 번호 부재도 단독으로 좌표 계산을 보류하지 않습니다. 결합 기반 feature의 준비가 끝났다는 뜻은 아닙니다.

명시적 물 부재는 물 후보 그룹 수 0과 `explicit_water_not_observed`로 기록합니다. 물 매개 상호작용이 실제로 0이라고 단정하지 않습니다. 금속을 포함한 유기 리간드를 단원자 금속 후보와 구분합니다. 최종 금속 결합 feature는 아직 계산하지 않습니다.

## 결과 파일

| 파일 | 행 단위와 내용 |
|---|---|
| system_input_audit.csv | 시스템당 한 행. 복사본 수, 입력 경로·해시, 검토 사유, 오류 |
| input_entities.csv | 입력의 체인 인스턴스당 한 행. 분자 종류, 서열/SMILES, 조성, 역할 검토 사유 |
| input_details.jsonl | 성공적으로 읽은 시스템당 한 줄. 원본 해시·수정 시각, 입력 구문, 명시적 연결 정보 |
| selected_pose_roles.csv | 선정 pose당 한 행. 대응 결과, 물/금속 관찰, 보류 사유 |
| selected_entity_mapping.csv | 선정 pose의 입력 체인 인스턴스당 한 행. 대응 상태와 출력 체인 |
| selected_atom_sets.jsonl | 위 대응과 CIF 해시, 대응된 중원자의 1부터 시작하는 atom_site 행 번호 |
| selected_observed_entities.jsonl | 출력 entity/체인 그룹별 관찰 서열, 조성, 원자 행 번호 |
| review_summary.csv | 전체 시스템의 검토 사유 및 선정 pose의 모델별 보류 사유 집계 |
| audit_report.json | 실행 범위, 버전, 오류 수, 입력 출처, 한계와 요약 |
| RUN_COMPLETE.json | 점검 종료 기록. 존재만으로 feature 준비 완료를 의미하지 않음 |

JSONL은 한 줄에 JSON 객체 하나를 저장하는 형식입니다. CSV 안의 `_json` 열은 복합 값을 담은 JSON 문자열입니다. 원자 행 번호는 파일 해시가 같은 CIF에만 적용해야 합니다. 오류가 난 시스템·pose는 요약 CSV에 보존되며 해당 상세 행은 없을 수 있습니다.

## 로그 해석

로그 위치:

```text
Scoring_Function/XGBoost_based/logs/audit_input_roles_<작업ID>.out
Scoring_Function/XGBoost_based/logs/audit_input_roles_<작업ID>.err
```

정상적으로 점검이 끝나면 `STATUS: AUDIT_COMPLETE`, `SYSTEMS: 4603`, `SELECTED_POSES: 160`, 오류 수 0이 출력됩니다. 검토 대상이나 hold가 있어도 파일 점검 자체가 성공하면 AUDIT_COMPLETE입니다. 이는 모든 feature 준비 완료라는 뜻이 아닙니다.

파일/구문 오류 또는 실행 중 입력 변경은 `CHECK_REQUIRED`와 종료 코드 2로 표시합니다. 목록 검증이나 의존성 불러오기 등 실행 자체를 막는 문제는 FATAL과 종료 코드 1로 표시합니다. stderr의 RDKit 경고는 입력 SMILES 점검과 관련될 수 있으므로 요약 상태와 함께 확인합니다.

실행 후 우선 공유할 자료: `.out` 로그 전체, `.err` 내용, `review_summary.csv`, `audit_report.json`. 개별 사례 확인이 필요하면 그다음 관련 CSV를 봅니다.

## 검증 범위와 참고

로컬에서 제공된 네 개 CIF를 이용한 파싱·서열·원자 집합 대응과 경로 제한을 검증합니다. 로컬에는 RDKit이 없고 설치는 자동 승인 검토에서 차단되어, RDKit 호출 자체의 실행 검증은 서버의 기존 설치 환경에서 남아 있습니다. 로컬 통합 테스트는 고정된 ADP 조성 시험값을 주입하며, 이 대체는 배포 스크립트에는 포함하지 않습니다.

입력의 ID 문자열/목록과 SMILES 처리 방식은 공식 문서를 참고했습니다.

- https://github.com/google-deepmind/alphafold3/blob/main/docs/input.md
- https://www.rdkit.org/docs/GettingStartedInPython.html

기존 서버 환경에는 RDKit, Gemmi, PyArrow가 확인되어 있으므로 추가 설치는 하지 않습니다.
