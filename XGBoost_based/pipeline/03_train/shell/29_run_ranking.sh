#!/bin/bash
#SBATCH --job-name=ranking
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=logs/ranking_%j.out
#SBATCH --error=logs/ranking_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/03_train/shell/29_run_ranking.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# Process B 랭킹 모델(6-2). GPU 불필요, CPU만 씁니다.
#
# 본실행(세 가지 변경 전부 적용 — 이걸 먼저 돌립니다):
#   sbatch pipeline/03_train/shell/29_run_ranking.sh --tag rank_z
#
# 절제(본실행에서 효과가 확인된 뒤에만 의미가 있습니다):
#   정규화만        : sbatch pipeline/03_train/shell/29_run_ranking.sh --objective binary --tag bin_z
#   랭킹만          : sbatch pipeline/03_train/shell/29_run_ranking.sh --normalize none  --tag rank_raw
#   순위 정규화     : sbatch pipeline/03_train/shell/29_run_ranking.sh --normalize rank  --tag rank_pct
#   cat8 제외       : sbatch pipeline/03_train/shell/29_run_ranking.sh --exclude-categories cat8_ligand --tag rank_z_nocat8
#
# --tag 는 결과 폴더를 분리하므로 반복 실행 시 반드시 다르게 주세요.
# 기본값으로 28_run_baseline_f63 과 층별 비교표를 함께 출력합니다.
# test 923 시스템은 어떤 조합에서도 사용되지 않습니다.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
    exit 1
fi

project_dir="$sf_root"
base_python="${SF_PY_VINA_GPU}"
# 28번 러너와 같은 규칙입니다. 프로젝트 전용 venv가 있으면 그걸 쓰고, 없으면 공용 환경으로
# 되돌아갑니다.
venv_python="$project_dir/envs/pb/bin/python"
if [[ -x "$venv_python" ]]; then
    python_bin="$venv_python"
else
    python_bin="$base_python"
fi
script_path="$project_dir/pipeline/03_train/29_ranking_model.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '29_ranking_model.py 가 없습니다.' >&2; exit 1; }
# 29번은 28번을 모듈로 불러 평가 코드를 공유합니다.
[[ -r "$project_dir/pipeline/03_train/28_baseline_model.py" ]] || {
    printf '%s\n' '28_baseline_model.py 가 없습니다(29번이 import합니다).' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
ncpu="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$ncpu"
export OPENBLAS_NUM_THREADS="$ncpu"
export MKL_NUM_THREADS="$ncpu"
export NUMEXPR_NUM_THREADS="$ncpu"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '할당 CPU: %s\n' "$ncpu"
printf 'Python: %s\n' "$python_bin"
printf '실행 범위: Process B 랭킹 모델 학습 + Top-5 평가(dev 전용)\n'

exec "$python_bin" -B -u "$script_path" --threads "$ncpu" "$@"
