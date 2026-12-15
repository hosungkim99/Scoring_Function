#!/bin/bash
#SBATCH --job-name=ladder
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/ladder_%j.out
#SBATCH --error=logs/ladder_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/03_train/shell/40_run_ladder.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 다음 사이클 3단계. "B1(affinity 단독)과 같은 성능을 내는 가장 단순한 형태"를 dev 에서 찾습니다.
# GPU 불필요. **test 를 열지 않습니다.** dev out-of-fold(18번 클러스터 폴드)로만 잽니다.
#
# 왜 (39번 결과, 2026-11-10)
#   굳힌 7-feature XGBoost 가 test 에서 affinity_score_only 단독과 구분되지 않았습니다
#   (k=1 537 vs 540, p=0.85). 나머지 6개 feature 의 기여는 0~+0.01 로 지금 데이터로는
#   못 잽니다. 그러면 질문은 "이기는 학습기"가 아니라 **"같으면서 외우지 않는 형태"**가
#   있는가로 바뀝니다. 현재 모델의 암기 격차는 0.15 입니다(in-sample +0.1991 vs OOF +0.0494).
#   그리고 다음 단계(합의 feature 추출)를 어떤 학습기 위에 얹을지를 여기서 정합니다.
#
# 사다리 — feature 집합 × 학습기, 칸 10개 (사전 등록)
#   F1 affinity 1개 / F3 gnina 3개 / F7 anchor 7개 / F7C = F7 + 시스템 내 상수 전부
#   linear(z-score + 로지스틱) / xgb(37번과 동일) / xgb_mono(단조 제약) / xgb_small(깊이2, 100트리)
#   칸 7(F7×xgb)이 현재 모델이며 35번 dev OOF +0.0494 를 재현해야 합니다.
#   칸 10(F7C×xgb)이 "상수 15개를 넣으면 달라지나"의 직접 검증입니다.
#
# 측정   dev OOF 5폴드 × 시드 5개(선형은 결정적이라 1개). 경계 2.0Å·1.0Å. k=1·3·5. 규칙 A.
#        in-sample 도 같이 재서 암기 격차 = in-sample − OOF 를 냅니다.
# 판정   동급 = OOF k=1 lift >= B1 − 2·SE(B1). 동급 중 암기 격차 최소를 제안합니다.
#
# 비용   xgb 칸 8개 × 시드 5 × (폴드 5 + 전체 1) = 240회 학습. 32번이 15설정을 2분대에
#        돌렸으므로 30분~1시간 예상. 4시간을 요청합니다.
#
# 본실행:
#   sbatch pipeline/03_train/shell/40_run_ladder.sh --tag first
#
# 사후 칸 포함 (first 결과를 본 뒤 추가한 칸 11~14 + k=5 조건. 사전 등록 아님):
#   sbatch pipeline/03_train/shell/40_run_ladder.sh --tag second --post-hoc
#   칸 1~10 도 같은 설정으로 다시 돌아 한 폴더에서 비교합니다(약 1분 추가).
#
# --tag 는 결과 폴더를 분리합니다. 기존 폴더를 덮어쓰지 않습니다.
# 이 작업은 메모리를 요청하지 않습니다(--mem 을 주면 이 클러스터에서 거부됩니다).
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
script_path="$project_dir/pipeline/03_train/40_learner_ladder.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || {
    printf '%s\n' '40_learner_ladder.py 가 없습니다.' >&2; exit 1; }
# 40번은 39 -> 38 -> 36 -> 35 -> 34 -> 33 -> 32 -> 31 -> 30 -> 29 -> 28 순으로 모듈을
# 불러옵니다. 경계 재라벨·평가·통계·학습 코드를 그대로 씁니다.
for dep in 07_benchmark/39_baseline_contrast.py 04_validation/38_rank_diagnosis.py \
           02_feature_selection/36_subset_distribution.py 05_test/35_test_evaluation.py \
           02_feature_selection/34_union_test.py 02_feature_selection/33_combination_search.py \
           02_feature_selection/32_feature_selection.py 03_train/31_combined_model.py \
           03_train/30_graded_model.py 03_train/29_ranking_model.py \
           03_train/28_baseline_model.py; do
    [[ -r "$project_dir/pipeline/$dep" ]] || {
        printf '%s 가 없습니다(40번이 import합니다).\n' "$dep" >&2; exit 1; }
done
# 선형 학습기는 sklearn 을 씁니다(28·29·30번이 이미 쓰던 환경).
"$python_bin" -c 'import sklearn, xgboost' 2>/dev/null || {
    printf '%s\n' 'sklearn 또는 xgboost 를 불러오지 못합니다. Python 환경을 확인하세요.' >&2
    exit 1; }

# 37번 결과 폴더 — feature 목록과 35번 dev OOF 기준값(provenance.json)을 읽습니다.
freeze_given=0
for arg in "$@"; do
    [[ "$arg" == '--freeze-dir' || "$arg" == --freeze-dir=* ]] && freeze_given=1
done
extra_args=()
if [[ "$freeze_given" -eq 0 ]]; then
    freeze_dir=''
    for name in 37_run_freeze_v2 37_run_freeze_v1; do
        if [[ -r "$project_dir/out/models/$name/feature_order.json" \
           && -r "$project_dir/out/models/$name/provenance.json" ]]; then
            freeze_dir="$project_dir/out/models/$name"
            break
        fi
    done
    if [[ -z "$freeze_dir" ]]; then
        printf '%s\n' '37번 결과(feature_order.json + provenance.json)를 찾지 못했습니다.' >&2
        printf '%s\n' 'out/models 아래에 있는 폴더:' >&2
        ls -1 "$project_dir/out/models" >&2 2>/dev/null || true
        printf '%s\n' '--freeze-dir 로 직접 지정해 다시 제출하세요.' >&2
        exit 1
    fi
    extra_args+=(--freeze-dir "$freeze_dir")
else
    freeze_dir='(사람이 지정)'
fi

export PYTHONDONTWRITEBYTECODE=1
ncpu="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$ncpu"
export OPENBLAS_NUM_THREADS="$ncpu"
export MKL_NUM_THREADS="$ncpu"
export NUMEXPR_NUM_THREADS="$ncpu"

printf '작업 ID: %s\n' "$SLURM_JOB_ID"
printf '할당 CPU: %s\n' "$ncpu"
printf 'Python: %s\n' "$python_bin"
printf '37번 결과: %s\n' "$freeze_dir"
printf '실행 범위: feature 집합 × 학습기 사다리 (dev OOF 만. test 안 엶)\n'

exec "$python_bin" -B -u "$script_path" --threads "$ncpu" \
     "${extra_args[@]+"${extra_args[@]}"}" "$@"
