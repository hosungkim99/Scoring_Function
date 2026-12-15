#!/bin/bash
#SBATCH --job-name=train_classical
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/03_train/classical_%j.out
#SBATCH --error=logs/03_train/classical_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd GNN_based && sbatch pipeline/03_train/shell/run_train_classical.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 고전 채점자(선형·XGBoost)를 **GNN 분할로 재학습**합니다. 산출물: out/train_classical/<tag>/
#
# [GPU 를 요청하지 않는 이유] 선형은 파라미터 8개, XGBoost 는 100트리·깊이2 입니다.
# 전부 CPU 입니다. 그래서 --gres 가 없고, GPU 2장은 GNN 쪽이 계속 쓸 수 있습니다.
#
# [파이썬이 protenix 가 아닌 이유] 이 스크립트는 torch 를 쓰지 않고 xgboost·sklearn 을
# 씁니다. 그 둘은 vina_gpu 에 있습니다. protenix 에는 xgboost 가 없습니다.
#
# [test 는 기본으로 안 엽니다] --splits 기본값이 val 입니다. 이 칸들은 GNN test 를
# 한 번도 본 적이 없으므로, 여는 순간이 이 모델들의 첫 test 입니다. val 을 먼저 보세요.
#
# 실행 예 — 순서대로:
#   ① 코드 경로 확인 (시드 1개·칸 2개. 5분 안)
#      sbatch pipeline/03_train/shell/run_train_classical.sh --tag smoke --quick
#   ② val 전체 (칸 8개 × 시드 5개. 30~60분 예상)
#      sbatch pipeline/03_train/shell/run_train_classical.sh --tag val1
#   ③ val + test  (test 를 엽니다. ② 를 보고 나서)
#      sbatch pipeline/03_train/shell/run_train_classical.sh --tag full1 --splits val,test
#   ④ 라벨 결함 타겟 제외 — GNN 쪽 354/331 모수와 맞춥니다
#      sbatch pipeline/03_train/shell/run_train_classical.sh --tag clean1 \
#             --splits val,test --exclude-systems label_issue_systems.csv
#
# 비용: 칸 8개. xgb 칸 6개 × 시드 5개 = 30회 학습. 깊이2·100트리는 회당 수십 초,
#       깊이6·400트리(F7_xgb_mono)는 회당 수 분. 전체 30~60분 예상. 4시간 요청.
#       메모리는 요청하지 않습니다(피처 행렬에서 필요한 열만 읽습니다).
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch 로 제출하세요.' >&2
    exit 1
fi

work_dir="${SF_WORK_DIR:-$sf_root}"
# xgboost·sklearn·pyarrow 가 있는 환경. 다른 환경을 쓰려면:
#   sbatch --export=ALL,SCORING_FUNCTION_PYTHON=<...>/bin/python <이 파일>
python_bin="${SCORING_FUNCTION_PYTHON:-${SF_PY_VINA_GPU}}"
script_path="$work_dir/pipeline/03_train/train_classical.py"
config_path="$work_dir/configs/default_config.yaml"

[[ -x "$python_bin" ]] || { printf 'Python 실행 파일이 없습니다: %s\n' "$python_bin" >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '스크립트가 없습니다: %s\n' "$script_path" >&2; exit 1; }
[[ -r "$config_path" ]] || { printf '설정 파일이 없습니다: %s\n' "$config_path" >&2; exit 1; }

# [중요] 활성화된 다른 conda 환경이 import 경로에 끼어들지 못하게 막습니다.
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1

# 필요한 패키지를 먼저 확인합니다. 30분 돌린 뒤 import 에서 죽는 일을 막습니다.
env -u PYTHONPATH -u PYTHONHOME "$python_bin" -I -c \
    'import pandas, numpy, pyarrow, xgboost, sklearn' 2>/dev/null || {
    printf '%s\n' 'pandas·numpy·pyarrow·xgboost·sklearn 중 하나를 불러오지 못했습니다.' >&2
    printf '  환경: %s\n' "$python_bin" >&2
    exit 1; }

# 분할 산출물 — 01_split 을 먼저 돌렸는지 확인합니다.
split_dir="$work_dir/out/prepare_splits"
for name in train val test; do
    [[ -r "$split_dir/$name.csv" ]] || {
        printf '분할 파일이 없습니다: %s/%s.csv\n' "$split_dir" "$name" >&2
        printf '  01_split/prepare_splits.py 를 먼저 돌리세요.\n' >&2
        exit 1; }
done

# 피처 행렬 — 설정에 적힌 경로가 실제로 있는지 확인합니다.
matrix="$(sed -n 's/^[[:space:]]*feature_matrix_parquet:[[:space:]]*\(.*[^[:space:]]\)[[:space:]]*$/\1/p' \
          "$config_path" | head -1)"
if [[ -n "$matrix" && ! -r "$matrix" ]]; then
    printf '피처 행렬을 읽을 수 없습니다: %s\n' "$matrix" >&2
    printf '  --matrix 로 직접 지정하거나 설정을 고치세요.\n' >&2
    exit 1
fi

mkdir -p "$work_dir/logs/03_train"
ncpu="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$ncpu"
export OPENBLAS_NUM_THREADS="$ncpu"
export MKL_NUM_THREADS="$ncpu"
export NUMEXPR_NUM_THREADS="$ncpu"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '할당 CPU: %s\n' "$ncpu"
printf '파이썬: %s\n' "$python_bin"
printf '피처 행렬: %s\n' "${matrix:-설정에서 못 읽음(스크립트가 다시 읽습니다)}"
printf '실행 범위: 고전 채점자를 GNN 분할로 재학습 (GPU 안 씀)\n'

exec "$python_bin" -I -B -u "$script_path" \
    --work-dir "$work_dir" \
    --config "$config_path" \
    --threads "$ncpu" \
    "$@"
