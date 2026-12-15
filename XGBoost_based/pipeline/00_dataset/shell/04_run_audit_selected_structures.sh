#!/bin/bash
#SBATCH --job-name=audit_selected_structures
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=logs/audit_selected_structures_%j.out
#SBATCH --error=logs/audit_selected_structures_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/00_dataset/shell/04_run_audit_selected_structures.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 노드 메모리가 Slurm에 1 MiB로 등록되어 있으므로 명시적인 메모리 요청을 생략합니다.
# 이 설정은 실제 메모리 사용량의 상한을 보장하지 않습니다.
# 선정된 160개 예측 구조를 순차 점검하며 GPU는 요청하지 않습니다.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 bash로 직접 실행하지 말고 sbatch로 제출하세요.' >&2
    exit 1
fi
if (( $# != 0 )); then
    printf '%s\n' '이 파일은 인자를 받지 않는 선정 구조 점검용입니다.' >&2
    exit 1
fi

# 공유 가상환경은 변경하지 않고 기존 Python 실행 파일만 사용합니다.
project_dir="$sf_root"
python_bin="${SF_PY_VINA_GPU}"
script_path="$project_dir/pipeline/00_dataset/04_audit_selected_structures.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '구조 점검 Python 파일을 확인하세요.' >&2; exit 1; }

# 바이트코드 생성을 막고 수치 라이브러리의 스레드를 하나로 제한합니다.
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 선정된 160개 CIF의 입력 표현 점검\n'

# 임시 파일과 캐시 경로는 Python 코드가 해당 실행의 out 폴더 아래로 설정합니다.
# exec를 사용하여 Python의 종료 코드가 작업 종료 코드에 반영되도록 합니다.
exec "$python_bin" -B -u "$script_path" 
