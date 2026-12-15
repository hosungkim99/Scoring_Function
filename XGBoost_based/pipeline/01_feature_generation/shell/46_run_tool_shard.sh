#!/bin/bash
#SBATCH --job-name=tool_shard
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=08:00:00
#SBATCH --array=0-199%64
#SBATCH --output=logs/tool_shard_%A_%a.out
#SBATCH --error=logs/tool_shard_%A_%a.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/46_run_tool_shard.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 표준 도구 feature 전체 생산(46, 샤드). PoseBusters(타당성)·ProLIF(상호작용) 값을 모든 pose 에서 뽑습니다.
# GPU 불필요, CPU 만. **GT·라벨을 읽지 않습니다.** 직접 구현(42·43번)은 지우지 않고 새 묶음으로 더합니다.
#
# 왜: 본 대조(294498)에서 시스템 내 rho 가 pose 에너지 0.62 · 각도 0.62 · H-bond 받개 0.47 · strain 0.66
#     으로 0.7 미달. 직접 구현은 같은 종류를 재지만 같은 pose 순위를 주지 않았습니다.
#
# 1) 표본(샤드 모드 점검) — 시스템 20개를 5 샤드로, 시스템당 pose 10개:
#      sbatch --array=0-4 pipeline/01_feature_generation/shell/46_run_tool_shard.sh \
#             --max-systems 20 --num-shards 5 --poses-per-system 10 --tag sample
#    끝나면 병합(--allow-partial)해서 결측·상수 비율·오류를 봅니다.
# 2) 본실행 — 전체 (태그 full 은 표본 대조 폴더가 이미 써서 all 을 씁니다):
#      sbatch pipeline/01_feature_generation/shell/46_run_tool_shard.sh --tag all
#
# --num-shards 는 --array 크기와 반드시 같게(기본 200 = array 0-199).
# 체크포인트가 둘입니다. 끝낸 샤드(.done)는 통째로, 끝낸 시스템(shards/partial_XXXX/)은 샤드 안에서
# 건너뜁니다. 시간 초과로 죽어도 같은 명령으로 재제출하면 남은 시스템만 계산합니다.
# 비용: 정상 샤드는 ≈2.3시간(294820 샤드 12: 2,300 pose, pose 당 3.7초). 294820 에서 109개가 8시간에
#       걸린 원인은 거대 수용체(1aon)와 pose 하나에서 멈추는 ProLIF(1yyz)였고, 0.2.2/0.2.3 이
#       12Å 포켓 자르기·pose 당 제한 시간(PoseBusters 120s, ProLIF 300s)·연속 3회 초과 시 시스템 건너뜀으로
#       막습니다. 따라서 어떤 시스템도 샤드를 잡아 두지 못합니다. 메모리는 요청하지 않습니다.
# 못 끝낸 샤드만 다시 (squeue 에 tool_shard 가 없을 때):
#      cd out/toolcheck/46_run_toolcheck_all/shards && missing=$(for i in $(seq 0 199); do #          [ -f $(printf 'shard_%04d.done' $i) ] || printf '%d,' $i; done); echo "${missing%,}"; cd -
#      sbatch --time=16:00:00 --array=<그 목록>%64 pipeline/01_feature_generation/shell/46_run_tool_shard.sh --tag all
#
# 46_toolcheck.py 는 common/paths.py 가 없는 단독 사본에서도 같은 폴더의 41·42번을 찾아 돕니다.
set -euo pipefail

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch(array)로 제출하세요.' >&2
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
[[ -r "$script_path" ]] || { printf '%s\n' '46_toolcheck.py 를 찾지 못했습니다.' >&2; exit 1; }
script_dir="$(dirname "$script_path")"
[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
for name in 41_consensus_features.py 42_validity_features.py; do
    [[ -r "$script_dir/$name" ]] || { printf '%s 가 없습니다(46번이 import 합니다).\n' "$name" >&2; exit 1; }
done
"$python_bin" -c 'import posebusters, prolif, gemmi, rdkit, openbabel, pyarrow' 2>/dev/null || {
    printf '%s\n' 'posebusters/prolif/gemmi/rdkit/openbabel/pyarrow 중 불러오지 못하는 것이 있습니다.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
NCPU="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$NCPU"
export OPENBLAS_NUM_THREADS="$NCPU"
export MKL_NUM_THREADS="$NCPU"
export NUMEXPR_NUM_THREADS="$NCPU"

printf '작업 ID: %s 배열 작업: %s\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '스크립트: %s\n' "$script_path"
printf '실행 범위: 표준 도구 feature 추출 샤드 %s (PoseBusters + ProLIF, CPU %s코어, 라벨 미사용)\n' \
       "$SLURM_ARRAY_TASK_ID" "$NCPU"

exec "$python_bin" -B -u "$script_path" --shard-index "$SLURM_ARRAY_TASK_ID" "$@"
