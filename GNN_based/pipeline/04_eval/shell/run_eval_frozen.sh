#!/bin/bash
#SBATCH --job-name=gnn_eval_frozen
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/04_eval/eval_frozen_%j.out
#SBATCH --error=logs/04_eval/eval_frozen_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/04_eval/shell/run_eval_frozen.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# **고정 분할의 test 923계**에서 블라인드 재순위. 실험 이름을 인자로 받습니다.
#
#   sbatch pipeline/04_eval/shell/run_eval_frozen.sh gat_recipe_frozen gat_hybrid_frozen
#
# 산출물: out/evaluate_ranking_frozen/test_predictions_<실험>.csv
# 그 다음은 analysis 쪽:  analysis/pipeline/02b_import_gnn_predictions.py
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch 로 제출하세요. 로그인 노드에는 GPU 가 없습니다.' >&2
    exit 1
fi

(( $# > 0 )) || { printf '실험 이름을 하나 이상 주세요.\n' >&2; exit 1; }

work_dir="${SF_WORK_DIR:-$sf_root}"
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_PROTENIX}}"
script_path="$work_dir/pipeline/04_eval/evaluate_ranking.py"
config_path="$work_dir/configs/default_config.yaml"
split_dir="$work_dir/out/prepare_splits_frozen"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s\n' "$python_bin" >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s\n' "$script_path" >&2; exit 1; }
[[ -r "$split_dir/test.csv" ]] || {
    printf '고정 분할이 없습니다. run_frozen_split.sh 를 먼저 돌리세요.\n' >&2; exit 1; }
for e in "$@"; do
    [[ -r "$work_dir/out/train_gnn/$e/best_model.pt" ]] || {
        printf '학습 산출물이 없습니다: out/train_gnn/%s/best_model.pt\n' "$e" >&2; exit 1; }
done

unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '할당 GPU: %s\n' "${CUDA_VISIBLE_DEVICES:-없음}"
printf '실행 범위: 고정 분할 test 923계 재순위 — %s\n' "$*"

exec "$python_bin" -I -B -u "$script_path" \
    --work-dir "$work_dir" \
    --config "$config_path" \
    --split-dir "$split_dir" \
    --out-name evaluate_ranking_frozen \
    --split test \
    --experiments "$@"
