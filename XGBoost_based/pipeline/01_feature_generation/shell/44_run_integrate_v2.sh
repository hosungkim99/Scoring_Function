#!/bin/bash
#SBATCH --job-name=integrate_v2
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/integrate_v2_%j.out
#SBATCH --error=logs/integrate_v2_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/44_run_integrate_v2.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 통합 행렬 v2 — 26번 최종 행렬 + 41 합의 + 42 타당성 + 43 상호작용. GT 미사용.
# 검사 둘(시스템 내 상수 >= 0.99, 생성기 η² >= 0.95)을 기존·신규 전부에 걸고
# 통과한 것만 feature_catalog.csv 에 넣습니다(하류 호환). 전체·사유는 feature_catalog_full.csv.
#
#   sbatch pipeline/01_feature_generation/shell/44_run_integrate_v2.sh --tag v2
#
# 하류(45번 이후, 또는 기존 28~40번)는 --matrix out/feature_matrix_all/44_run_integrate_v2_v2 로 씁니다.
# 수 분 안에 끝납니다. 메모리는 요청하지 않습니다.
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
script_path="$project_dir/pipeline/01_feature_generation/44_integrate_v2.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '44_integrate_v2.py 가 없습니다.' >&2; exit 1; }
[[ -r "$project_dir/pipeline/01_feature_generation/41_consensus_features.py" ]] || {
    printf '%s\n' '41_consensus_features.py 가 없습니다(44번이 import 합니다).' >&2; exit 1; }
for p in out/feature_matrix_all/26_run_integrate_all_final/unified_all.parquet \
         out/consensus/41_run_consensus_full/consensus_features.parquet \
         out/validity/42_run_validity_full/validity_features.parquet \
         out/interaction_geom/43_run_interaction_full/interaction_features.parquet; do
    [[ -r "$project_dir/$p" ]] || { printf '입력 없음: %s\n' "$p" >&2; exit 1; }
done

export PYTHONDONTWRITEBYTECODE=1
ncpu="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$ncpu"
export OPENBLAS_NUM_THREADS="$ncpu"
export MKL_NUM_THREADS="$ncpu"
export NUMEXPR_NUM_THREADS="$ncpu"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 범위: 통합 행렬 v2 (26 + 41·42·43, 검사 둘, 라벨 미사용)\n'

exec "$python_bin" -B -u "$script_path" --threads "$ncpu" "$@"
