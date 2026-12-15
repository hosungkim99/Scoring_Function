#!/bin/bash
#SBATCH --job-name=gnn_split
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=logs/01_split/split_%j.out
#SBATCH --error=logs/01_split/split_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/01_split/shell/run_split.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# Step 1 — 디렉터리 세팅 · 데이터 점검 · 누수 없는 Train/Val/Test 분할.
# 라벨 CSV 와 메타 CSV 만 읽고 DATA_DIR 은 stat 만 합니다. 쓰기는 전부 WORK_DIR 안입니다.
#
# 분할은 모든 실험(gat_hybrid · gat_pure · egnn_hybrid)이 공유하므로 **한 번만** 돌립니다.
# 실험별 config 는 여기서 쓰지 않습니다(분할에 영향을 주는 값이 공통 파일에만 있음).
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch 로 제출하세요.' >&2
    exit 1
fi

work_dir="${SF_WORK_DIR:-$sf_root}"
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_VINA_GPU}}"
script_path="$work_dir/pipeline/01_split/prepare_splits.py"
config_path="$work_dir/configs/default_config.yaml"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s\n' "$python_bin" >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s\n' "$script_path" >&2; exit 1; }
[[ -r "$config_path" ]] || { printf '설정 파일이 없습니다: %s\n' "$config_path" >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 데이터 유효성 점검 + 클러스터 단위 80/10/10 분할 (모든 실험 공유)\n'

# 감사 범위·분할 비율·시드는 configs/default_config.yaml 의 split 섹션에서 옵니다.
# 뒤에 붙인 인자는 그대로 전달되므로 설정을 고치지 않고 한 번만 바꿔 돌릴 수 있습니다.
#   sbatch pipeline/01_split/shell/run_split.sh --overwrite
#   sbatch pipeline/01_split/shell/run_split.sh --audit-scope full --overwrite
exec "$python_bin" -B -u "$script_path" \
    --work-dir "$work_dir" \
    --config "$config_path" \
    --audit-workers "${SLURM_CPUS_PER_TASK:-16}" \
    "$@"
