#!/bin/bash
#SBATCH --job-name=paired
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd analysis && sbatch pipeline/run_paired.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 이미 나온 per_target_all.csv 로 **짝 bootstrap 95% 구간만** 다시 낸다.
# 학습을 하지 않으므로 몇 분이면 끝난다.
#
# 2026-10-12 현재 모든 비교가 점추정뿐이라, 그 차이들이 유의한지 확인하는 단계다.
#   - xgb − ridge (전체, 그리고 performance_group 구간별)
#   - xgb − 최대 군집의 중심   (실무 기본값 대비)
#   - xgb − pt2만 + ranking_score  (model_specific의 1등이었던 단순 규칙)
#   - calib=isotonic − calib=none  (A4 보정이 값을 했나)
#   - xgb(pct) − xgb(centred)      (표현 차이)
#
# 기준선 하나(BASE)에 대해 **모든 방법**을 비교하고, 거기에 위 쌍들을 더한다.
# performance_group별로도 나눠 낸다(target_master 가 있을 때).
#
#   sbatch pipeline/run_paired.sh
#   RUN=../Linear_based/out/models/evalA sbatch pipeline/run_paired.sh
#   BASE="최대 군집의 중심" sbatch pipeline/run_paired.sh
#
# 읽기는 $WORK(shared), 쓰기는 $SELF/out 과 $SELF/logs 안에서만 한다.
set -u
WORK=$sf_root/../shared          # 읽기: 공통 데이터·스크립트
SELF=$sf_root        # 쓰기: 이 폴더의 out·logs
DIST=${SF_DISTILL_ROOT}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
RUN=${RUN:-../XGBoost_based/out/models/xgb}
BASE=${BASE:-ridge all (alpha=100)}
MASTER=${MASTER:-$DIST/analysis/data/target_master.csv}

NCPU=$(nproc)
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

PT="$SELF/$RUN/per_target_all.csv"
[ -s "$PT" ] || { echo "없음: $PT"; exit 1; }

echo "paired (job ${SLURM_JOB_ID:-?}) run=$RUN base=$BASE"
date

ARGS=(--per-target "$PT" --vs "$BASE"
      --pair "xgb all (centred)"        "최대 군집의 중심"
      --pair "xgb all (pct)"            "최대 군집의 중심"
      --pair "xgb all (centred)"        "pt2만 + ranking_score"
      --pair "xgb all (pct)"            "pt2만 + ranking_score"
      --pair "xgb all (pct)"            "xgb all (centred)"
      --pair "ridge all (calib=isotonic)" "ridge all (calib=pct)"
      --pair "ridge decorr top-20 (alpha=100)" "최대 군집의 중심"
      -o "$SELF/$RUN/paired_ci.csv")
[ -s "$MASTER" ] && ARGS+=(--target-master "$MASTER") \
                 || echo "주의: target_master 없음 -> 전체만 낸다 ($MASTER)"

"$PY" "$SELF/pipeline/paired_ci.py" "${ARGS[@]}" "$@"
rc=$?
date
echo "rc=$rc  결과: $RUN/paired_ci.csv"
exit $rc
