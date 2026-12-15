#!/bin/bash
#SBATCH --job-name=build_labels
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/build_labels_%j.out
#SBATCH --error=logs/build_labels_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/00_dataset/shell/24_run_build_labels.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 전체 460k pose의 sc_rmsd 정답 라벨 테이블을 생성합니다(Process A 라벨 단계).
# 평가 CSV(약 46만 행)의 sc_rmsd를 키로 정리만 하므로 1코어로 수 분이면 끝나는 가벼운 작업입니다.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
    exit 1
fi
# 24번 인자(--tag, --index-parquet 등)를 그대로 넘깁니다.
# 예: sbatch pipeline/00_dataset/shell/24_run_build_labels.sh --tag idxcheck

project_dir="$sf_root"
python_bin="${SF_PY_VINA_GPU}"
script_path="$project_dir/pipeline/00_dataset/24_build_labels.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
# 24번은 02(pose 세계 상수)와 05→04→03(경로 보호·저장) 모듈을 import합니다.
for name in 00_dataset/02_build_pose_index.py 00_dataset/03_select_representative_systems.py \
            00_dataset/04_audit_selected_structures.py 00_dataset/05_audit_input_roles.py \
            00_dataset/24_build_labels.py; do
    [[ -r "$project_dir/pipeline/$name" ]] || { printf '필요한 파일 없음: %s\n' "$name" >&2; exit 1; }
done

# 기존 가상환경을 그대로 사용하며 바이트코드 파일 생성을 막습니다.
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 전체 460k pose sc_rmsd 정답 라벨 테이블 생성(GT는 정답 라벨로만 사용)\n'

# 임시 파일과 캐시는 Python 코드가 허용된 결과 폴더 아래로 설정합니다.
exec "$python_bin" -B -u "$script_path" "$@"
