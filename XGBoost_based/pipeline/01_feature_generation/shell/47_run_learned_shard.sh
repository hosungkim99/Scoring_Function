#!/bin/bash
#SBATCH --job-name=learned_shard
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=06:00:00
#SBATCH --array=0-199%64
#SBATCH --output=logs/learned_shard_%A_%a.out
#SBATCH --error=logs/learned_shard_%A_%a.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/47_run_learned_shard.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 학습된 pose 평가 점수(47, 샤드). GenScore zero-shot 점수 + co-folding 신뢰도를 모든 pose 에서 뽑습니다.
# CPU 만 씁니다(추론은 가볍고 그래프 생성이 병목). **GT·라벨을 읽지 않습니다.**
#
# 왜: "모델이 구조에서 직접 배운 점수" 가 affinity(gnina 경험식)를 대신할 수 있는지, 처음부터 GNN 을
#     학습하기 전에 공개 가중치로 먼저 봅니다. 평가는 45 에서 dev OOF 로 합니다.
#
# 준비(한 번): vina_gpu 에 conda install -c conda-forge pytorch-cpu pytorch_geometric pytorch_scatter prody,
#             GenScore 저장소를 envs/GenScore 에 clone (다른 자리면 --genscore-dir 로 지정).
#
# 1) 표본 — 시스템 20개를 5 샤드로, 시스템당 pose 10개:
#      sbatch --array=0-4 pipeline/01_feature_generation/shell/47_run_learned_shard.sh \
#             --max-systems 20 --num-shards 5 --poses-per-system 10 --tag sample
#    끝나면 병합(--allow-partial)해서 결측·상수 비율·오류·신뢰도 커버리지를 봅니다.
# 2) 본실행 — 전체:
#      sbatch pipeline/01_feature_generation/shell/47_run_learned_shard.sh --tag all
#
# --num-shards 는 --array 크기와 반드시 같게(기본 200 = array 0-199).
# 체크포인트가 둘(샤드 .done, 시스템 partial_XXXX/). 죽어도 같은 명령으로 재제출하면 남은 것만 계산.
# 시스템당 채점은 fork 자식에서 --system-timeout(900초) 안에 끝나야 하고, 넘기면 그 시스템만 error.
set -euo pipefail

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch(array)로 제출하세요.' >&2
    exit 1
fi

project_dir="$sf_root"
# vina_gpu 환경에 pytorch-cpu·pytorch_geometric·pytorch_scatter·prody 를 설치해 그대로 씁니다(2026-11-13).
python_bin="${SF_PY_VINA_GPU}"
[[ -x "$python_bin" ]] || { printf '%s\n' 'vina_gpu 파이썬을 찾지 못했습니다.' >&2; exit 1; }
script_path="$project_dir/pipeline/01_feature_generation/47_learned_scores.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '47_learned_scores.py 를 찾지 못했습니다.' >&2; exit 1; }
script_dir="$(dirname "$script_path")"
for name in 46_toolcheck.py 41_consensus_features.py 42_validity_features.py; do
    [[ -r "$script_dir/$name" ]] || { printf '%s 가 없습니다(47번이 import 합니다).\n' "$name" >&2; exit 1; }
done
[[ -d "$project_dir/envs/GenScore/trained_models" ]] || {
    printf '%s\n' 'envs/GenScore/trained_models 가 없습니다. 저장소를 clone 하세요.' >&2; exit 1; }
"$python_bin" -c 'import torch, torch_geometric, torch_scatter, MDAnalysis, prody, rdkit, gemmi, pyarrow' 2>/dev/null || {
    printf '%s\n' 'torch/torch_geometric/torch_scatter/MDAnalysis/prody/rdkit/gemmi/pyarrow 중 불러오지 못하는 것이 있습니다.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
NCPU="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$NCPU"
export OPENBLAS_NUM_THREADS="$NCPU"
export MKL_NUM_THREADS="$NCPU"
export NUMEXPR_NUM_THREADS="$NCPU"

printf '작업 ID: %s 배열 작업: %s\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '스크립트: %s\n' "$script_path"
printf '실행 범위: 학습된 pose 점수(GenScore) + 신뢰도 샤드 %s (CPU %s코어, 라벨 미사용)\n' \
       "$SLURM_ARRAY_TASK_ID" "$NCPU"

exec "$python_bin" -B -u "$script_path" --shard-index "$SLURM_ARRAY_TASK_ID" --threads "$NCPU" "$@"
