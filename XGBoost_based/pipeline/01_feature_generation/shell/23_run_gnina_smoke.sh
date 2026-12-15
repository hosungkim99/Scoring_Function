#!/bin/bash
#SBATCH --job-name=gnina_smoke
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/gnina_smoke_%j.out
#SBATCH --error=logs/gnina_smoke_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/23_run_gnina_smoke.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# gnina docking score smoke test: 소수 pose에서 score_only vs local_only를 모두 추출합니다.
# gnina은 singularity 컨테이너로 실행하며(--nv로 GPU 전달). normal 파티션엔 RTX4090(sm_89)과
# RTX PRO 6000 Blackwell(sm_120)이 섞여 있는데, 컨테이너 PyTorch가 Blackwell용 CUDA 커널이 없어
# 거기선 죽습니다(CUDA error: no kernel image). 그래서 --gres=gpu:RTX4090:1로 GPU 종류를 고정합니다.
# 먼저 LIMIT=2로 dry run 후 out/gnina_smoke/.../raw_samples.json에서 CNNscore 파싱을 확인하고 LIMIT을
# 늘리세요. 다른 gnina 명령은 GNINA_CMD로 덮어씁니다.
set -euo pipefail

project_dir="$sf_root"
python_bin="${SF_PY_VINA_GPU}"
script_path="$project_dir/pipeline/01_feature_generation/23_gnina_smoke.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }
gnina_cmd="${GNINA_CMD:-singularity exec --nv ${SF_SINGULARITY_BIND:+--bind $SF_SINGULARITY_BIND} ${SF_GNINA_SIF} gnina}"
LIMIT="${LIMIT:-20}"

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
for name in 00_dataset/05_audit_input_roles.py 01_feature_generation/06_map_ligand_atoms.py \
            01_feature_generation/23_gnina_smoke.py; do
    [[ -r "$project_dir/pipeline/$name" ]] || { printf '필요한 파일 없음: %s\n' "$name" >&2; exit 1; }
done

command -v singularity >/dev/null || { printf '%s\n' 'singularity를 찾을 수 없습니다.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
# 요청한 코어 수(4)에 맞춰 스레드 상한을 둡니다(코어 수 불일치로 작업이 중지되지 않게).
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

printf '실행 범위: gnina smoke test(score_only vs local_only), limit %s\n' "$LIMIT"
exec "$python_bin" -B -u "$script_path" --gnina "$gnina_cmd" --limit "$LIMIT"
