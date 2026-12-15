#!/bin/bash
#SBATCH --job-name=train_frozen
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/03_train/frozen_%j.out
#SBATCH --error=logs/03_train/frozen_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/03_train/shell/run_train_frozen.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# **3세대 고정 분할로** 학습합니다. 실험 이름 하나를 인자로 받습니다.
#
#   sbatch pipeline/03_train/shell/run_train_frozen.sh gat_recipe
#   sbatch pipeline/03_train/shell/run_train_frozen.sh gat_hybrid --epochs 1
#
# configs/<이름>.yaml 로 돌리고 out/train_gnn/<이름>_frozen/ 에 씁니다.
# 원래 분할로 돈 out/train_gnn/<이름>/ 은 건드리지 않습니다.
#
# 왜 다시 도는가. GNN 은 자기 분할(train 3,221 / val 427 / test 393)로 돌았고
# XGBoost·Linear 는 고정 분할(dev 3,680 / test 923)로 돌았습니다. test 셋이 다르면
# 한 축에 못 올립니다. 저장된 가중치로 추론만 하면 GNN 이 학습에 쓴 계가 섞여
# 누수입니다. 그래서 분할을 맞춰 처음부터 다시 돕니다.
#
# GPU 종류를 고정하는 이유는 run_train_gat_recipe.sh 의 주석과 같습니다.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch 로 제출하세요. 로그인 노드에는 GPU 가 없습니다.' >&2
    exit 1
fi

exp="${1:-}"
[[ -n "$exp" ]] || { printf '실험 이름을 주세요. 예: sbatch %s gat_recipe\n' "$0" >&2; exit 1; }
shift

work_dir="${SF_WORK_DIR:-$sf_root}"
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_PROTENIX}}"
script_path="$work_dir/pipeline/03_train/train_gnn.py"
config_path="$work_dir/configs/$exp.yaml"
split_dir="$work_dir/out/prepare_splits_frozen"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s\n' "$python_bin" >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s\n' "$script_path" >&2; exit 1; }
[[ -r "$config_path" ]] || { printf '설정 파일이 없습니다: %s\n' "$config_path" >&2; exit 1; }
[[ -r "$split_dir/train.csv" ]] || {
    printf '고정 분할이 없습니다. run_frozen_split.sh 를 먼저 돌리세요.\n' >&2; exit 1; }
[[ -r "$work_dir/out/extract_features/graph_spec.json" ]] || {
    printf 'Step 2 산출물이 없습니다.\n' >&2; exit 1; }

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '할당 GPU: %s\n' "${CUDA_VISIBLE_DEVICES:-없음}"
printf '실행 범위: %s 를 고정 분할로 학습 -> out/train_gnn/%s_frozen\n' "$exp" "$exp"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

exec "$python_bin" -I -B -u "$script_path" \
    --work-dir "$work_dir" \
    --config "$config_path" \
    --split-dir "$split_dir" \
    --exp-name "${exp}_frozen" \
    --num-workers 4 \
    --require-cuda \
    "$@"
