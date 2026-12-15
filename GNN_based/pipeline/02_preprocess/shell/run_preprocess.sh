#!/bin/bash
#SBATCH --job-name=gnn_preprocess
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=logs/02_preprocess/preprocess_%j.out
#SBATCH --error=logs/02_preprocess/preprocess_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/02_preprocess/shell/run_preprocess.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# Step 2 — 3D 포켓 그래프 추출. 모든 GNN 모델이 공유하므로 **한 번만** 돌립니다.
#
# consensus·confidence 는 다시 계산하지 않습니다. 기존 XGBoost_based 의 결과를
# paths.feature_matrix_parquet 에서 가져옵니다.
#
# 중단되면 --resume 을 붙여 다시 제출하세요. done_systems.txt 에 적힌 시스템을 건너뜁니다.
#   sbatch pipeline/02_preprocess/shell/run_preprocess.sh --resume
#
# 처음에는 반드시 파일럿을 먼저 돌려 시간과 실패율을 재세요(인자 없이 돌리면 파일럿입니다).
#   srun --pty -c 8 bash -c '... extract_features.py --scope pilot --workers 8'
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch 로 제출하세요.' >&2
    exit 1
fi

work_dir="${SF_WORK_DIR:-$sf_root}"
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_VINA_GPU}}"
script_path="$work_dir/pipeline/02_preprocess/extract_features.py"
config_path="$work_dir/configs/default_config.yaml"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s\n' "$python_bin" >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s\n' "$script_path" >&2; exit 1; }
[[ -r "$config_path" ]] || { printf '설정 파일이 없습니다: %s\n' "$config_path" >&2; exit 1; }
# src/ 가 없으면 워커가 전부 죽습니다. 여기서 먼저 멈춥니다.
for name in graph_builder run_readme; do
    [[ -r "$work_dir/src/$name.py" ]] || { printf 'src/%s.py 가 없습니다.\n' "$name" >&2; exit 1; }
done
# Step 1 산출물이 입력입니다.
[[ -r "$work_dir/out/prepare_splits/train.csv" ]] || {
    printf 'Step 1 산출물이 없습니다. prepare_splits.py 를 먼저 돌리세요.\n' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 46만 포즈의 3D 포켓 그래프 추출 (모든 GNN 모델 공유)\n'

exec "$python_bin" -B -u "$script_path" \
    --work-dir "$work_dir" \
    --config "$config_path" \
    --scope full \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    "$@"
