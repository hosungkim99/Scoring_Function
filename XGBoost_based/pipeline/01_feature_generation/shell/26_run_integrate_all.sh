#!/bin/bash
#SBATCH --job-name=integrate_all
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/integrate_all_%j.out
#SBATCH --error=logs/integrate_all_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/26_run_integrate_all.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 전체 460k pose feature 통합 + sc_rmsd 라벨 결합(Process A 마무리, ④).
# 인자 없이 제출하면 기본 경로(A6c + P2Rank + 라벨 + 분할)로 통합합니다.
# 아직 없는 추출원(P2Rank·gnina)은 경로가 없으면 자동으로 생략되므로,
# 중간 점검용으로 지금 먼저 돌려볼 수 있습니다.
#   예) 중간 통합(현재)     : sbatch pipeline/01_feature_generation/shell/26_run_integrate_all.sh --tag nopocket
#   예) cat5 포함(P2Rank 후): sbatch pipeline/01_feature_generation/shell/26_run_integrate_all.sh --tag withpocket
#   예) gnina까지 최종      : sbatch pipeline/01_feature_generation/shell/26_run_integrate_all.sh --gnina <gnina.parquet> --tag final
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
    exit 1
fi

project_dir="$sf_root"
python_bin="${SF_PY_VINA_GPU}"
script_path="$project_dir/pipeline/01_feature_generation/26_integrate_all.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
# 26번은 05→04→03(경로 보호·저장) 모듈을 import합니다.
for name in 00_dataset/03_select_representative_systems.py \
            00_dataset/04_audit_selected_structures.py 00_dataset/05_audit_input_roles.py \
            01_feature_generation/26_integrate_all.py; do
    [[ -r "$project_dir/pipeline/$name" ]] || { printf '필요한 파일 없음: %s\n' "$name" >&2; exit 1; }
done

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 전체 460k feature 통합 + sc_rmsd 라벨 결합(④)\n'

exec "$python_bin" -B -u "$script_path" "$@"
