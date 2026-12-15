#!/bin/bash
#SBATCH --job-name=baseline
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/baseline_%j.out
#SBATCH --error=logs/baseline_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/03_train/shell/28_run_baseline.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# Process B 베이스라인(6). GPU가 필요 없고 CPU만 씁니다.
#   기준선(63 feature 전체):
#     sbatch pipeline/03_train/shell/28_run_baseline.sh --tag f63
#   gnina 제외(증분 측정):
#     sbatch pipeline/03_train/shell/28_run_baseline.sh --exclude-categories cat2_gnina --tag no_gnina
#   P2Rank 제외:
#     sbatch pipeline/03_train/shell/28_run_baseline.sh --exclude-categories cat5_pocket --tag no_pocket
#   시스템 수준 상수(cat8) 제외:
#     sbatch pipeline/03_train/shell/28_run_baseline.sh --exclude-categories cat8_ligand --tag no_cat8
# --tag 는 결과 폴더를 분리하므로 반복 실행 시 반드시 다르게 주세요.
# test 923 시스템은 어떤 조합에서도 사용되지 않습니다.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
    exit 1
fi

project_dir="$sf_root"
base_python="${SF_PY_VINA_GPU}"
# 부스팅 라이브러리는 공용 vina_gpu 환경이 아니라 프로젝트 안의 전용 venv에 설치합니다.
# 여러 사람이 함께 쓰는 환경($SF_PY_VINA_GPU)을 건드리지 않기 위한 조치입니다. venv가 없으면 공용 환경으로
# 되돌아가지만, 그 경우 xgboost/sklearn이 없어 import 단계에서 멈춥니다.
venv_python="$project_dir/envs/pb/bin/python"
if [[ -x "$venv_python" ]]; then
    python_bin="$venv_python"
else
    python_bin="$base_python"
fi
script_path="$project_dir/pipeline/03_train/28_baseline_model.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '28_baseline_model.py 가 없습니다.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
ncpu="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$ncpu"
export OPENBLAS_NUM_THREADS="$ncpu"
export MKL_NUM_THREADS="$ncpu"
export NUMEXPR_NUM_THREADS="$ncpu"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '할당 CPU: %s\n' "$ncpu"
printf '실행 범위: Process B 베이스라인 학습 + Top-5 평가(dev 전용)\n'

printf 'Python: %s
' "$python_bin"

exec "$python_bin" -B -u "$script_path" --threads "$ncpu" "$@"
