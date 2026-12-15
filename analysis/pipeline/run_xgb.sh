#!/bin/bash
#SBATCH --job-name=xgb
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd analysis && sbatch pipeline/run_xgb.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# Ridge vs XGBoost. 평가 틀(클러스터 5-fold, success/regret, 짝 bootstrap)은
# 그대로 두고 모델만 바꿔 같은 표에 나란히 둔다.
#
# **기존 feature 표로 돈다.** full/consensus_full.csv(158개 풀)를 쓰므로
# 1단계 재계산이 끝나기를 기다리지 않아도 된다. 재계산이 끝난 뒤에는
# run_measure.sh 에 --with-xgb 를 붙여 146개 구성으로 다시 돌린다.
#
# 'centred' 표현은 Ridge와 입력이 완전히 같다. 따라서 둘의 차이가 곧
# **모델 효과**다. 'pct'는 타겟 내 백분위로, 트리에 더 맞는 표현이다.
#
#   sbatch pipeline/run_xgb.sh
#   sbatch pipeline/run_xgb.sh --xgb-objective rank:pairwise
#   OUT=../XGBoost_based/out/models/xgb_deep sbatch pipeline/run_xgb.sh --xgb-depth 7 --xgb-rounds 800
#
# 읽기는 $WORK(shared), 쓰기는 $SELF/out 과 $SELF/logs 안에서만 한다.
set -u
SF=$sf_root/..                   # 저장소 루트
WORK=$SF/shared          # 읽기: 공통 데이터·스크립트
SELF=$sf_root        # 로그는 이 폴더. 결과는 $OUT 이 가리키는 계열 폴더
PIPE=${PIPE:-$WORK/pipeline}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
CONFIG=${CONFIG:-$SF/XGBoost_based/configs/xgb1.yaml}
CFGIO="$SF/shared/src/config_io.py"

[ -r "$CONFIG" ] || { echo "설정 파일이 없습니다: $CONFIG"; exit 1; }
NAME=$("$PY" "$CFGIO" "$CONFIG" --name) || { echo "설정을 읽지 못했습니다: $CONFIG"; exit 1; }
# 설정 이름이 곧 출력 폴더 이름입니다.
OUT=${OUT:-../XGBoost_based/out/models/$NAME}
mapfile -t CFGARGS < <("$PY" "$CFGIO" "$CONFIG" --argv)

NCPU=$(nproc)                     # export보다 먼저. nproc은 OMP_NUM_THREADS를 본다
# xgboost는 스레드를 써야 한다. 1로 묶으면 안 된다.
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

"$PY" -c "import xgboost; print('xgboost', xgboost.__version__)" || {
  echo "xgboost 없음"; exit 1; }

for f in candidates_full.csv consensus_full.csv labels_full.csv; do
  [ -s "$WORK/full/$f" ] || { echo "없음: full/$f"; exit 1; }
done

echo "$NAME (job ${SLURM_JOB_ID:-?}) config=$CONFIG out=$OUT nproc=$NCPU node=$(hostname -s)"
date
mkdir -p "$SELF/$OUT"
# 돌릴 때 쓴 설정을 결과 옆에 남깁니다.
"$PY" "$CFGIO" "$CONFIG" --dump > "$SELF/$OUT/config_used.yaml"

"$PY" "$PIPE/4_train_full.py" \
    "${CFGARGS[@]}" \
    --out "$SELF/$OUT" \
    "$@"
rc=$?
date
echo "rc=$rc  결과: $OUT"
exit $rc
