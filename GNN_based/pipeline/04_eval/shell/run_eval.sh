#!/bin/bash
#SBATCH --job-name=gnn_eval
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/04_eval/eval_%j.out
#SBATCH --error=logs/04_eval/eval_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/04_eval/shell/run_eval.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# Step 4 — test 셋 블라인드 재순위와 베이스라인 비교.
# 기본은 test 입니다. 개선을 시험할 때는 뒤에 --split val 을 붙이세요.
#   sbatch pipeline/04_eval/shell/run_eval.sh --split val
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s
' '이 파일은 sbatch 로 제출하세요. 로그인 노드에는 GPU 가 없습니다.' >&2
    exit 1
fi

work_dir="${SF_WORK_DIR:-$sf_root}"
# vina_gpu 의 torch 는 CPU 전용 빌드입니다. CUDA 빌드가 있는 환경을 씁니다.
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_PROTENIX}}"
script_path="$work_dir/pipeline/04_eval/evaluate_ranking.py"
config_path="$work_dir/configs/default_config.yaml"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s
' "$python_bin" >&2; exit 1; }
env -u PYTHONPATH -u PYTHONHOME "$python_bin" -I -c 'import sys, torch; sys.exit(0 if torch.version.cuda else 1)' 2>/dev/null || {
    printf 'torch 가 CPU 전용 빌드입니다: %s
' "$python_bin" >&2
    printf 'SCORING_FUNCTION_PYTHON 으로 CUDA 빌드 환경을 지정하세요.
' >&2
    exit 1; }
[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s
' "$script_path" >&2; exit 1; }
for name in dataset models losses pose_cache; do
    [[ -r "$work_dir/src/$name.py" ]] || { printf 'src/%s.py 가 없습니다.
' "$name" >&2; exit 1; }
done
[[ -r "$work_dir/out/extract_features/graph_spec.json" ]] || {
    printf 'Step 2 산출물이 없습니다.
' >&2; exit 1; }
[[ -d "$work_dir/out/train_gnn" ]] || {
    printf 'Step 3 산출물이 없습니다. 학습을 먼저 돌리세요.
' >&2; exit 1; }

# 활성화된 다른 conda 환경이 import 경로에 끼어들지 못하게 막습니다.
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

printf '작업 ID: %s
' "$SLURM_JOB_ID"
printf '실행 노드: %s
' "${SLURMD_NODENAME:-미확인}"
printf '할당 GPU: %s
' "${CUDA_VISIBLE_DEVICES:-없음}"
printf '실행 범위: test 블라인드 재순위 + 기준선 비교 + 짝 SE
'

exec "$python_bin" -I -B -u "$script_path"     --work-dir "$work_dir"     --config "$config_path"     "$@"
