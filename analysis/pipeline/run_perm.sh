#!/bin/bash
#SBATCH --job-name=perm
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd analysis && sbatch pipeline/run_perm.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 묶음 단위 순열 중요도. "어떤 feature가 좋은가"를 **success / regret**으로 잰다.
#
# 방법
#   1. fold의 학습분으로 XGBoost를 한 번 학습한다
#   2. 검증분에서 묶음 하나를 골라 **타겟 안에서** 값을 섞는다
#      -> 분포는 그대로 두고 "타겟 안 순서" 정보만 파괴한다
#   3. 다시 예측해 성적을 재고, 원래와의 하락폭을 그 묶음의 중요도로 본다
#   4. 묶음마다 반복, fold 5개 평균. **구간별로 따로** 낸다
#
# 왜 묶음 단위인가
#   합의도 97개 중 상관 0.9 기준 독립적인 것은 49개뿐이다. 쌍둥이 하나만 섞으면
#   나머지가 대신해 둘 다 안 중요해 보인다. 묶어서 섞으면 그 문제가 사라진다.
#
# 왜 gain 중요도를 안 쓰나
#   gain은 "학습 손실을 줄인 정도"이지 "1등 적중을 올린 정도"가 아니다. 그리고
#   중복 feature끼리 점수를 나눠 가져 둘 다 중간 순위로 떨어진다.
#
# 시간을 줄이려고 무작위 k개·보정 비교·top-k 스윕은 뺐다.
#
# 입력 표는 4_train_full.py 기본값을 쓴다 — consensus2 + structure(물리) + pocket.
# 신규 3계열(합의도 접촉 8 / 포켓 6 / 원소쌍 25)과 물리 48이 여기서 처음 측정된다.
# --perm-rep 기본값은 centred다 (2026-10-12: centred를 쓰기로 정했다).
#
#   sbatch pipeline/run_perm.sh
#   sbatch pipeline/run_perm.sh --perm-model ridge        # 선형 쪽 중요도
#   sbatch pipeline/run_perm.sh --perm-repeats 5
#
# 읽기는 $WORK(shared), 쓰기는 $SELF/out 과 $SELF/logs 안에서만 한다.
set -u
SF=$sf_root/..                   # 저장소 루트
WORK=$SF/shared          # 읽기: 공통 데이터·스크립트
SELF=$sf_root        # 로그는 이 폴더. 결과는 $OUT 이 가리키는 계열 폴더
PIPE=${PIPE:-$WORK/pipeline}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
CONFIG=${CONFIG:-$SF/Linear_based/configs/perm.yaml}
CFGIO="$SF/shared/src/config_io.py"

[ -r "$CONFIG" ] || { echo "설정 파일이 없습니다: $CONFIG"; exit 1; }
NAME=$("$PY" "$CFGIO" "$CONFIG" --name) || { echo "설정을 읽지 못했습니다: $CONFIG"; exit 1; }
# 설정 이름이 곧 출력 폴더 이름입니다.
OUT=${OUT:-../Linear_based/out/models/$NAME}
mapfile -t CFGARGS < <("$PY" "$CFGIO" "$CONFIG" --argv)

NCPU=$(nproc)                     # export보다 먼저. nproc은 OMP_NUM_THREADS를 본다
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

for f in candidates_full.csv consensus2_full.csv structure_full.csv \
         pocket_full.csv labels_full.csv; do
  [ -s "$WORK/full/$f" ] || { echo "없음: full/$f  -- run_merge.sh 를 먼저"; exit 1; }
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
echo "rc=$rc  결과: $OUT/perm_importance.csv"
exit $rc
