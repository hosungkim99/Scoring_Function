#!/bin/bash
#SBATCH --job-name=contrast
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/contrast_%j.out
#SBATCH --error=logs/contrast_%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd XGBoost_based && sbatch pipeline/07_benchmark/shell/39_run_contrast.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 다음 사이클 2단계. "굳힌 모델이 기존 점수 하나보다 나은가"를 test 에서 판정합니다.
# GPU 불필요. **학습이 없고 추출도 없습니다.** 통합 행렬과 37번 model.json 만 읽습니다.
#
# 왜 이걸 39번(pose 간 거리 추출)보다 먼저 하는가
#   35·37·38번은 전부 **무작위**만 대조군으로 썼습니다. 무작위는 너무 약합니다.
#   "scoring function 을 만들었다"고 말하려면 최소한 자기 입력 중 가장 센 하나보다
#   나아야 하는데, 그 비교를 test 에서 한 번도 하지 않았습니다.
#
#   로컬 예비 계산(2026-11-09)에서 affinity_score_only 단독이 test 에서
#     k=1 +0.0382 / k=3 +0.0347 / k=5 +0.0277
#   로 나와 굳힌 모델(+0.0324 / +0.0249 / +0.0191)보다 세 지점 전부 높았습니다.
#   차이는 4~7 타깃으로 잡음 범위이나 방향이 일치하고 dev 에서는 반대였습니다.
#   짝지은 McNemar 로 확정해야 합니다.
#
# 같이 재는 것 — 지표 포화
#   2.0Å 에서 무작위가 이미 k=5 에서 0.8985 를 맞혀 여백이 10.15%p 뿐입니다.
#   sc_rmsd 가 행렬에 있으므로 경계를 조여 다시 재는 데 추출도 학습도 필요 없습니다.
#   1.0Å 에서 여백 약 2배, 0.5Å 에서 약 3배입니다. 등급 경계가 sc_rmsd < 1.0 을
#   최고 등급으로 주므로 이 모델은 1.0Å 을 학습했는데 거기서 평가한 적이 없습니다.
#
# 재는 것 네 가지
#   (1) 경계별 x 점수원별 x k별 성공률·lift (규칙 A)
#       점수원 = 무작위 / 굳힌 모델 / 주 대조군 B1·B2 / 참고용 단독 전부
#   (2) 모델 vs B1, 모델 vs B2 짝지은 McNemar 정확검정 (test)
#   (3) 여백과 회수율 — 경계가 포화하는지
#   (4) 공통 부분집합(가장 엄한 경계의 eligible)에서 경계별 비교
#
# *** test 를 다시 엽니다. --reuse-test 없이는 실행되지 않습니다. ***
#   이번이 네 번째입니다(35·36·38번에서 이미 열렸습니다). 여기서는 아무 설정도
#   고르지 않으므로 선택 편향이 늘지 않지만 횟수는 기록에 남깁니다.
#
# 본실행:
#   sbatch pipeline/07_benchmark/shell/39_run_contrast.sh --reuse-test --tag first
#
# 37번 폴더를 직접 지정할 때:
#   sbatch pipeline/07_benchmark/shell/39_run_contrast.sh --reuse-test --tag first \
#          --freeze-dir out/models/37_run_freeze_v2
#
# --tag 는 결과 폴더를 분리합니다. 기존 폴더를 덮어쓰지 않습니다.
# 이 작업은 메모리를 요청하지 않습니다(--mem 을 주면 이 클러스터에서 거부됩니다).
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf '%s\n' '이 파일은 sbatch로 제출하세요.' >&2
    exit 1
fi

reuse_test=0
for arg in "$@"; do
    [[ "$arg" == '--reuse-test' ]] && reuse_test=1
done
if [[ "$reuse_test" -eq 0 ]]; then
    printf '%s\n' 'test 를 다시 여는 실행입니다(네 번째).' >&2
    printf '%s\n' '열려면 --reuse-test 를 직접 적어 제출하세요.' >&2
    printf '%s\n' '  sbatch pipeline/07_benchmark/shell/39_run_contrast.sh --reuse-test --tag first' >&2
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
script_path="$project_dir/pipeline/07_benchmark/39_baseline_contrast.py"
# 모든 스크립트가 common/paths.py 의 경로 등록표를 읽습니다.
# 서버 반영 때 common/ 을 빠뜨리면 전부 멈추므로 여기서 먼저 확인합니다.
paths_registry="$project_dir/pipeline/common/paths.py"
[[ -r "$paths_registry" ]] || {
    printf '%s\n' 'common/paths.py 가 없습니다(경로 등록표).' >&2; exit 1; }

[[ -x "$python_bin" ]] || { printf '%s\n' 'Python 실행 파일을 확인하세요.' >&2; exit 1; }
[[ -r "$script_path" ]] || {
    printf '%s\n' '39_baseline_contrast.py 가 없습니다.' >&2; exit 1; }
# 39번은 38 -> 36 -> 35 -> 34 -> 33 -> 32 -> 31 -> 30 -> 29 -> 28 순으로 모듈을
# 불러옵니다. 측정·규칙·동점 처리 코드를 그대로 써서 35·38번과 의미를 맞춥니다.
for dep in 04_validation/38_rank_diagnosis.py 02_feature_selection/36_subset_distribution.py \
           05_test/35_test_evaluation.py 02_feature_selection/34_union_test.py \
           02_feature_selection/33_combination_search.py \
           02_feature_selection/32_feature_selection.py 03_train/31_combined_model.py \
           03_train/30_graded_model.py 03_train/29_ranking_model.py \
           03_train/28_baseline_model.py; do
    [[ -r "$project_dir/pipeline/$dep" ]] || {
        printf '%s 가 없습니다(39번이 import합니다).\n' "$dep" >&2; exit 1; }
done

# 37번 결과 폴더 — feature 목록과 굳힌 모델, 그리고 대조용 기준값을 읽습니다.
freeze_given=0
for arg in "$@"; do
    [[ "$arg" == '--freeze-dir' || "$arg" == --freeze-dir=* ]] && freeze_given=1
done
extra_args=()

if [[ "$freeze_given" -eq 0 ]]; then
    freeze_dir=''
    for name in 37_run_freeze_v2 37_run_freeze_v1; do
        if [[ -r "$project_dir/out/models/$name/model.json" \
           && -r "$project_dir/out/models/$name/feature_order.json" \
           && -r "$project_dir/out/models/$name/provenance.json" ]]; then
            freeze_dir="$project_dir/out/models/$name"
            break
        fi
    done
    if [[ -z "$freeze_dir" ]]; then
        printf '%s\n' '37번 결과를 찾지 못했습니다.' >&2
        printf '%s\n' '(model.json + feature_order.json + provenance.json 이 필요합니다)' >&2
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
printf '실행 범위: 단독 대조군 비교 + 경계 재측정 (학습·추출·선택 없음)\n'
printf 'test 재사용: 사람이 --reuse-test 로 명시함 (네 번째)\n'

exec "$python_bin" -B -u "$script_path" --threads "$ncpu" \
     "${extra_args[@]+"${extra_args[@]}"}" "$@"
