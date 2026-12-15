#!/bin/bash
#SBATCH --job-name=gnn_frozen_split
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/01_split/frozen_split_%j.out
#SBATCH --error=logs/01_split/frozen_split_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/01_split/shell/run_frozen_split.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 3세대 고정 분할을 GNN 이 읽는 형식으로 옮겨 적습니다.
# 새로 쪼개지 않고 기존 포즈 표의 split 열만 다시 매깁니다 — 특징 추출은 그대로 씁니다.
#
#   sbatch pipeline/01_split/shell/run_frozen_split.sh
#
# 산출물: out/prepare_splits_frozen/{train,val,test}.csv
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch 로 제출하세요.' >&2
    exit 1
fi

work_dir="${SF_WORK_DIR:-$sf_root}"
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_VINA_GPU}}"
script_path="$work_dir/pipeline/01_split/make_frozen_split.py"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s\n' "$python_bin" >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s\n' "$script_path" >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 고정 분할 -> GNN 분할 디렉터리 (누수 확인 포함)\n'

exec "$python_bin" -B -u "$script_path" "$@"
