#!/bin/bash
#SBATCH --job-name=toolcheck
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --output=logs/toolcheck_%j.out
#SBATCH --error=logs/toolcheck_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/46_run_toolcheck.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 표준 도구 대조(46). 42번(타당성)·43번(상호작용) 직접 구현을 PoseBusters·ProLIF 와 표본에서 비교.
# GT 미사용. 전체 재추출 전에 "직접 구현 ≈ 표준 도구"인지 보는 것.
#
# 1) 탐침 — 시스템 2개, 시스템당 pose 10개. 두 도구의 열 이름·예시값을 찍는다:
#      sbatch pipeline/01_feature_generation/shell/46_run_toolcheck.sh --probe --max-systems 2 --poses-per-system 10 --tag probe
#    이 출력을 보고 46_toolcheck.py 의 POSEBUSTERS_MAP·PROLIF_MAP 을 맞춘 뒤
# 2) 본 대조 — 시스템 20개 전부:
#      sbatch pipeline/01_feature_generation/shell/46_run_toolcheck.sh --max-systems 20 --tag full
#
# --protonate 기본은 openbabel(pH 7.4, 서버에 있음). rdkit 은 대체용, pdbfixer 는 환경에 없음.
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

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '46_toolcheck.py 가 없습니다.' >&2; exit 1; }
for name in 01_feature_generation/41_consensus_features.py \
            01_feature_generation/42_validity_features.py; do
    [[ -r "$project_dir/pipeline/$name" ]] || {
        printf '%s 가 없습니다(46번이 import 합니다).\n' "$name" >&2; exit 1; }
done
"$python_bin" -c 'import posebusters, prolif, gemmi, rdkit, openbabel' 2>/dev/null || {
    printf '%s\n' 'posebusters/prolif/gemmi/rdkit 중 불러오지 못하는 것이 있습니다.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
ncpu="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$ncpu"
export OPENBLAS_NUM_THREADS="$ncpu"
export MKL_NUM_THREADS="$ncpu"
export NUMEXPR_NUM_THREADS="$ncpu"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 범위: PoseBusters·ProLIF 표본 대조 (라벨 미사용)\n'

exec "$python_bin" -B -u "$script_path" "$@"
