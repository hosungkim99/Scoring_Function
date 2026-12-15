#!/bin/bash
#SBATCH --job-name=tool_merge
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=logs/tool_merge_%j.out
#SBATCH --error=logs/tool_merge_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/46_run_tool_merge.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 표준 도구 feature 샤드 병합(46). shards/ 를 합쳐 tool_features.parquet 와 보고서를 씁니다.
# 44번(v3)이 이 parquet 를 읽어 cat12_posebusters·cat13_prolif 묶음으로 통합합니다.
#
# 표본 병합(샤드 5개만 있어도 완료로 침):
#   sbatch pipeline/01_feature_generation/shell/46_run_tool_merge.sh --tag sample --allow-partial
# 본실행 병합(전체 pose 수가 색인과 같아야 완료):
#   sbatch pipeline/01_feature_generation/shell/46_run_tool_merge.sh --tag all
#
# 샤드 배열이 전부 끝난 뒤 제출하세요(squeue 에 tool_shard 가 없어야 합니다).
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
script_path="$project_dir/pipeline/01_feature_generation/46_toolcheck.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '46_toolcheck.py 를 찾지 못했습니다.' >&2; exit 1; }
[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '스크립트: %s\n' "$script_path"
printf '실행 범위: 표준 도구 feature 샤드 병합\n'

exec "$python_bin" -B -u "$script_path" --merge "$@"
