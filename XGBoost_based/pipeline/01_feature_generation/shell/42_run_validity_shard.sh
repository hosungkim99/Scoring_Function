#!/bin/bash
#SBATCH --job-name=validity_shard
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --array=0-199%64
#SBATCH --output=logs/validity_shard_%A_%a.out
#SBATCH --error=logs/validity_shard_%A_%a.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/01_feature_generation/shell/42_run_validity_shard.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# feature 추가 (b) — 물리적 타당성 8개. RDKit 으로 직접 구현(PoseBusters 기본 경계값).
# GPU 불필요, CPU 만. **GT·라벨을 읽지 않습니다.** 41번의 읽기·매핑 재사용 코드를 공유합니다.
#
#   val_angle_viol_frac / val_aromatic_flat_max / val_double_bond_flat_max / val_stereo_mismatch
#   val_nonbond_lower_viol_frac / val_vdw_overlap_frac / val_torsion_energy / val_strain_energy
#
# 비용의 대부분은 MMFF 에너지 둘(수소 부가 후 최소화 2회, pose 당 0.1~0.5초 예상)입니다.
# --no-energy 를 주면 그 둘을 빼고 나머지 6개만 계산합니다(비용 확인용).
#
# 1) 표본 — 시스템 20개:
#      sbatch --array=0-4 pipeline/01_feature_generation/shell/42_run_validity_shard.sh \
#             --max-systems 20 --num-shards 5 --tag sample
# 2) 본실행:
#      sbatch pipeline/01_feature_generation/shell/42_run_validity_shard.sh --tag full
#
# --num-shards 는 --array 크기와 반드시 같게. 샤드 단위 체크포인트(.done)로 재개됩니다.
# 메모리는 요청하지 않습니다.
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
script_path="$project_dir/pipeline/01_feature_generation/42_validity_features.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }
NCPU="${SLURM_CPUS_PER_TASK:-2}"

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '42_validity_features.py 가 없습니다.' >&2; exit 1; }
[[ -r "$project_dir/pipeline/01_feature_generation/41_consensus_features.py" ]] || {
    printf '%s\n' '41_consensus_features.py 가 없습니다(42번이 import 합니다).' >&2; exit 1; }
for name in 00_dataset/03_select_representative_systems.py \
            00_dataset/04_audit_selected_structures.py 00_dataset/05_audit_input_roles.py \
            01_feature_generation/06_map_ligand_atoms.py \
            01_feature_generation/07_contact_features.py \
            01_feature_generation/08_contact_features_expanded.py \
            01_feature_generation/11_surface_features.py \
            01_feature_generation/19_combined_extractor.py \
            01_feature_generation/20_combined_extractor_full.py; do
    [[ -r "$project_dir/pipeline/$name" ]] || { printf '필요한 파일 없음: %s\n' "$name" >&2; exit 1; }
done
"$python_bin" -c 'import gemmi, rdkit, numpy, pandas, pyarrow; from rdkit.Chem import rdDistGeom, AllChem' 2>/dev/null || {
    printf '%s\n' 'gemmi/rdkit/numpy/pandas/pyarrow 중 불러오지 못하는 것이 있습니다.' >&2; exit 1; }

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$NCPU"
export OPENBLAS_NUM_THREADS="$NCPU"
export MKL_NUM_THREADS="$NCPU"
export NUMEXPR_NUM_THREADS="$NCPU"

printf '작업 ID: %s 배열 작업: %s\n' "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
printf '실행 노드: %s\n' "${SLURMD_NODENAME:-미확인}"
printf '실행 범위: 물리적 타당성 feature 추출 샤드 %s (CPU %s코어, 라벨 미사용)\n' "$SLURM_ARRAY_TASK_ID" "$NCPU"

exec "$python_bin" -B -u "$script_path" "$@"
