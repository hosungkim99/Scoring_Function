#!/bin/bash
#SBATCH --job-name=train_gat_listwise
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/03_train/gat_listwise_%j.out
#SBATCH --error=logs/03_train/gat_listwise_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/03_train/shell/run_train_gat_listwise.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 실험 gat_listwise 학습. 실행 스크립트는 한 벌이고 --config 만 다릅니다.
# 산출물: out/train_gnn/gat_listwise/
#
# [GPU 종류를 고정하는 이유] normal 파티션에는 RTX4090(sm_89)과 RTX PRO 6000
# Blackwell(sm_120)이 섞여 있습니다. 이 환경의 PyTorch 는 Blackwell 용 커널이 없어
# 그쪽에 배정되면 GPU 를 못 쓰고 조용히 CPU 로 떨어집니다. 그래서 gpu:RTX4090:1 입니다.
# --require-cuda 는 그래도 CPU 로 떨어지면 조용히 넘어가지 않고 멈추게 합니다.
#
# GPU 가 2장이므로 실험 둘을 동시에 올릴 수 있습니다.
# 뒤에 붙인 인자는 그대로 전달됩니다:  sbatch run_train_gat_listwise.sh --epochs 1
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s
' '이 파일은 sbatch 로 제출하세요. 로그인 노드에는 GPU 가 없습니다.' >&2
    exit 1
fi

work_dir="${SF_WORK_DIR:-$sf_root}"
# [GPU 학습용 파이썬] vina_gpu 의 torch 2.13.0 은 **CPU 전용 빌드**입니다
# (torch.version.cuda is None). 그 환경으로는 무슨 수를 써도 GPU 학습이 안 됩니다.
# 공용 환경을 고치는 대신, 이미 CUDA 빌드가 들어 있는 환경을 씁니다.
#   protenix 2.7.1+cu126 · chai1 2.6.0+cu124 · ligandmpnn_env 2.4.0+cu124 · casp_eval 2.2.1+cu121
# 다른 환경을 쓰려면:  sbatch --export=ALL,SCORING_FUNCTION_PYTHON=<...>/bin/python <이 파일>
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_PROTENIX}}"
script_path="$work_dir/pipeline/03_train/train_gnn.py"
config_path="$work_dir/configs/gat_listwise.yaml"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s
' "$python_bin" >&2; exit 1; }
# GPU 할당을 받아놓고 CPU 빌드로 학습을 시작하는 사고를 막습니다(실제로 겪었습니다).
env -u PYTHONPATH -u PYTHONHOME "$python_bin" -I -c 'import sys, torch; sys.exit(0 if torch.version.cuda else 1)' 2>/dev/null || {
    printf 'torch 가 CPU 전용 빌드입니다: %s
' "$python_bin" >&2
    printf 'SCORING_FUNCTION_PYTHON 으로 CUDA 빌드 환경을 지정하세요. 예:
' >&2
    printf '  sbatch --export=ALL,SCORING_FUNCTION_PYTHON=%s/chai1/bin/python $0
'         "${SF_ENV_ROOT}" >&2
    exit 1; }

[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s
' "$script_path" >&2; exit 1; }
[[ -r "$config_path" ]] || { printf '설정 파일이 없습니다: %s
' "$config_path" >&2; exit 1; }
for name in dataset models losses pose_cache; do
    [[ -r "$work_dir/src/$name.py" ]] || { printf 'src/%s.py 가 없습니다.
' "$name" >&2; exit 1; }
done
[[ -r "$work_dir/out/extract_features/graph_spec.json" ]] || {
    printf 'Step 2 산출물이 없습니다. extract_features.py 를 먼저 돌리세요.
' >&2; exit 1; }

# [중요] 활성화된 다른 conda 환경이 import 경로에 끼어들지 못하게 막습니다.
# sbatch 는 제출 셸의 환경을 그대로 넘깁니다. (vina_gpu) 가 활성화된 셸에서 내면
# PYTHONPATH 를 타고 vina_gpu 의 CPU 전용 torch 가 로드될 수 있습니다 —
# python_bin 은 protenix 인데 torch 는 vina_gpu 것이 되는 상황입니다.
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"   # CPU 실행 시 늘려 쓰세요

printf '작업 ID: %s
' "$SLURM_JOB_ID"
printf '실행 노드: %s
' "${SLURMD_NODENAME:-미확인}"
printf '할당 GPU: %s
' "${CUDA_VISIBLE_DEVICES:-없음}"
printf '실행 범위: gat_listwise 학습 (Top-1 성공률 기준 조기 종료)
'
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

exec "$python_bin" -I -B -u "$script_path"     --work-dir "$work_dir"     --config "$config_path"     --num-workers 4     --require-cuda     "$@"
