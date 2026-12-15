#!/bin/bash
#SBATCH --job-name=consensus_merge
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=logs/consensus_merge_%j.out
#SBATCH --error=logs/consensus_merge_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/41_run_consensus_merge.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 합의 feature 샤드 병합. 샤드 실행과 같은 --tag 를 주어야 합니다.
#   표본 병합 : sbatch pipeline/01_feature_generation/shell/41_run_consensus_merge.sh --tag sample --allow-partial
#   본실행 병합: sbatch pipeline/01_feature_generation/shell/41_run_consensus_merge.sh --tag full
#
# 병합이 하는 것
#   consensus_features.parquet  pose 별 feature 8개 + 진단 (26번 통합의 입력)
#   pairwise_rmsd.parquet       (system_id, i, j, lig_rmsd, ca_rmsd) — 선택 규칙(2Å 하드 제약)이 씀
#   시스템 내 분산 검사          feature 가 시스템 안에서 상수인 비율 (이번 사이클의 재발 방지 장치)
#   feature_spec.json, pose_status.csv, merge_report.json, RUN_COMPLETE.json
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
    exit 1
fi

project_dir="$sf_root"
base_python="${SF_PY_VINA_GPU}"
venv_python="$project_dir/envs/pb/bin/python"
if [[ -x "$venv_python" ]]; then
    python_bin="$venv_python"
else
    python_bin="$base_python"
fi
script_path="$project_dir/pipeline/01_feature_generation/41_consensus_features.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '41_consensus_features.py 가 없습니다.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 범위: 합의 feature 샤드 병합\n'

exec "$python_bin" -B -u "$script_path" --merge "$@"
