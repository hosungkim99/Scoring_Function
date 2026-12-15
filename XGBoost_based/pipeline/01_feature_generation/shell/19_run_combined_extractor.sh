#!/bin/bash
#SBATCH --job-name=combined_extractor
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/combined_extractor_%j.out
#SBATCH --error=logs/combined_extractor_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/19_run_combined_extractor.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 명시적 메모리 요청을 생략합니다. 선정 160개 pose를 CIF 1회 읽기로 통합 추출합니다(A6a).
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
    exit 1
fi
if (( $# != 0 )); then
    printf '%s\n' '이 실행 파일은 인자를 받지 않습니다.' >&2
    exit 1
fi

project_dir="$sf_root"
python_bin="${SF_PY_VINA_GPU}"
script_path="$project_dir/pipeline/01_feature_generation/19_combined_extractor.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
# 19번은 07·11·12·13·15·16(및 05→04→03)을 import하므로 모두 있어야 합니다.
for name in 00_dataset/03_select_representative_systems.py \
            00_dataset/04_audit_selected_structures.py 00_dataset/05_audit_input_roles.py \
            01_feature_generation/07_contact_features.py \
            01_feature_generation/11_surface_features.py \
            01_feature_generation/12_ligand_descriptors.py \
            01_feature_generation/13_water_metal_features.py \
            01_feature_generation/15_ligand_geometry.py \
            01_feature_generation/16_interaction_features.py \
            01_feature_generation/19_combined_extractor.py; do
    [[ -r "$project_dir/pipeline/$name" ]] || { printf '필요한 파일 없음: %s\n' "$name" >&2; exit 1; }
done

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 통합 단일패스 추출(cat1·2·3·4·6/7·8) + 표본 재현 self-validation (A6a)\n'

exec "$python_bin" -B -u "$script_path"
