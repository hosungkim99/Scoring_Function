#!/bin/bash
#SBATCH --job-name=reselect
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/reselect_%j.out
#SBATCH --error=logs/reselect_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/02_feature_selection/shell/45_run_reselect.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 재선별(45). 44번 후보 67개 중 도움이 되는 것을 고친 규칙으로 고릅니다. **test 를 열지 않습니다.**
#
#   행렬      44번 (상수 15개 없음)          학습기  xgb_small_mono (40번)
#   1단계     [affinity, f] 로 학습해 B1 대비 증분 >= 2σ  -> anchor
#   2단계     단계마다 부풀림 σ·sqrt(2 ln N) 을 먼저 계산
#   3단계     전진 선택: 현 집합 대비 증분 >= max(2σ, 부풀림) 인 최고 하나씩. 못 넘으면 중단
#   보고      k=3·5·1.0Å, 암기 격차. 판정은 사람이.
#
# first (anchor 합집합에서 출발, 2026-11-11 완료):
#   sbatch pipeline/02_feature_selection/shell/45_run_reselect.sh --tag first
#
# second (빈 집합 [affinity] 에서 출발 + 쌍 탐색 15개 + 다양성 규칙 평가):
#   sbatch pipeline/02_feature_selection/shell/45_run_reselect.sh --tag second --start empty --pair-pool 15
#
# 빠른 점검(시드 1개, 후보 10개 — 코드 경로 확인용. 결과는 쓰지 않음):
#   sbatch pipeline/02_feature_selection/shell/45_run_reselect.sh --tag smoke2 --quick --max-candidates 10 \
#          --start empty --pair-pool 4
#
# rest (0.4.0, 2026-11-19). B(3)·F7 의 feature 8개를 빼고 나머지만으로 조합을 찾습니다.
#   affinity_score_only 는 기준선이라 뺄 수 없습니다 — 모든 sigma 가 그것과의 짝지은 증분입니다.
#   --max-rounds 25  집합 크기 상한을 사실상 없앱니다(문턱이 멈춰 세웁니다)
#   --force-rounds 5 문턱을 못 넘은 뒤에도 5라운드 더 기록합니다. 최종 집합은 안 바뀝니다
#
#   sbatch pipeline/02_feature_selection/shell/45_run_reselect.sh --tag rest \
#          --start empty --pair-pool 15 --max-rounds 25 --force-rounds 5 \
#          --exclude cnn_affinity_score_only,cnn_score_score_only,lig_bond_len_max_A,ligand_sasa_complex_A2,pl_min_distance_A,top_pocket_score,cons_nn1_total,conf_iptm
#
# 비용: 1단계 66×25 = 1,650회 + 3단계 라운드당 ≤ 66×25회(empty 의 라운드 1 은 1단계 재사용)
#       + 쌍 탐색 105×25 = 2,625회. 작은 트리라 회당 ~0.5초. 2~3시간 예상. 6시간 요청.
#       다양성 규칙은 41번 out/consensus/41_run_consensus_full 의 쌍 RMSD 를 읽습니다(학습 없음).
#       메모리는 요청하지 않습니다.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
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
script_path="$project_dir/pipeline/02_feature_selection/45_reselect.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || { printf '%s\n' '45_reselect.py 가 없습니다.' >&2; exit 1; }
# 45번은 40 -> 39 -> 38 -> 36 -> 35 -> 34 -> 33 -> 32 -> 31 -> 30 -> 29 -> 28 을 import 합니다.
for dep in 03_train/40_learner_ladder.py 07_benchmark/39_baseline_contrast.py \
           04_validation/38_rank_diagnosis.py 02_feature_selection/36_subset_distribution.py \
           05_test/35_test_evaluation.py 02_feature_selection/34_union_test.py \
           02_feature_selection/33_combination_search.py \
           02_feature_selection/32_feature_selection.py 03_train/31_combined_model.py \
           03_train/30_graded_model.py 03_train/29_ranking_model.py \
           03_train/28_baseline_model.py; do
    [[ -r "$project_dir/pipeline/$dep" ]] || {
        printf '%s 가 없습니다(45번이 import합니다).\n' "$dep" >&2; exit 1; }
done
"$python_bin" -c 'import xgboost, sklearn' 2>/dev/null || {
    printf '%s\n' 'xgboost 또는 sklearn 을 불러오지 못합니다.' >&2; exit 1; }

# 44번 행렬 — 기본 경로가 없으면 멈춥니다.
matrix_given=0
for arg in "$@"; do
    [[ "$arg" == '--matrix' || "$arg" == --matrix=* ]] && matrix_given=1
done
if [[ "$matrix_given" -eq 0 ]]; then
    m="$project_dir/out/feature_matrix_all/44_run_integrate_v2_v2"
    [[ -r "$m/unified_all.parquet" && -r "$m/feature_catalog.csv" ]] || {
        printf '%s\n' '44번 행렬(44_run_integrate_v2_v2)이 없습니다. --matrix 로 지정하세요.' >&2
        ls -1 "$project_dir/out/feature_matrix_all" >&2 2>/dev/null || true
        exit 1; }
fi

export PYTHONDONTWRITEBYTECODE=1
ncpu="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$ncpu"
export OPENBLAS_NUM_THREADS="$ncpu"
export MKL_NUM_THREADS="$ncpu"
export NUMEXPR_NUM_THREADS="$ncpu"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '할당 CPU: %s\n' "$ncpu"
printf '실행 범위: 재선별 (dev OOF 만. test 안 엶)\n'

exec "$python_bin" -B -u "$script_path" --threads "$ncpu" "$@"
