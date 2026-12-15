#!/bin/bash
#SBATCH --job-name=meas2
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd shared && sbatch pipeline/run_measure.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 새 feature 구성으로 선별 + 학습 + 측정을 돌린다. 재설계 1단계의 결과를 보는 단계.
#
# 입력은 4_train_full.py 의 기본값을 그대로 쓴다 (ROOT = Scoring/):
#   full/candidates_full.csv   full/consensus2_full.csv
#   full/structure_full.csv    full/pocket_full.csv    full/labels_full.csv
#
# 생성 도구 표시(is_*)는 기본으로 빼고 돈다 (--model-indicators none).
# 2026-10-06 측정에서 상위 20개 중 4개가 도구 정체성을 읽고 있었기 때문이다.
#
#   sbatch pipeline/run_measure.sh
#   OUT=out/runs/meas3 sbatch pipeline/run_measure.sh
#   sbatch pipeline/run_measure.sh --model-indicators pt2     # 대조군
#
# 쓰기는 $WORK/out 과 $WORK/logs 안에서만 한다.
set -u
WORK=$sf_root
PIPE=${PIPE:-$WORK/pipeline}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
OUT=${OUT:-out/runs/meas2}

NCPU=$(nproc)                     # export보다 먼저. nproc은 OMP_NUM_THREADS를 본다
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

for f in candidates_full.csv consensus2_full.csv structure_full.csv \
         pocket_full.csv labels_full.csv; do
  if [ ! -s "$WORK/full/$f" ]; then
    echo "없음: full/$f  -- run_merge.sh 를 먼저 돌려야 한다"
    exit 1
  fi
done

echo "측정 (job ${SLURM_JOB_ID:-?}) out=$OUT nproc=$NCPU node=$(hostname -s)"
date
mkdir -p "$WORK/$OUT"

"$PY" "$PIPE/4_train_full.py" \
    --track ligand --missing ligand_rmsd \
    --model-indicators none \
    --out "$WORK/$OUT" \
    "$@"
rc=$?
date
echo "rc=$rc  결과: $OUT"
exit $rc
