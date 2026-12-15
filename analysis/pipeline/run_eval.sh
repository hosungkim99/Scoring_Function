#!/bin/bash
#SBATCH --job-name=evalA
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd analysis && sbatch pipeline/run_eval.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 2026-10-07 피드백 반영 실행. **기존 feature 표(158개 풀)로 돈다** —
# 1단계 재계산을 기다리지 않는다.
#
# 새로 나오는 것 5가지
#   1) 기준선 추가        "최대 군집의 중심" / "최대 군집 (무작위로 가름)" / "medoid 하나"
#                        -> 무작위를 하한으로 두는 것이 타당했는지 본다
#   2) success@k          k = 1,3,5,10. 상위 k개 안에 2 A 이내가 있는가
#   3) 무작위 k개 기준선   decorr 선별이 무작위보다 확실히 위에 있는지
#                        -> random_vs_selected.csv
#   4) 불확실성 2종       데이터(bootstrap 구간) / 모델(fold 간 변동)
#                        -> fold_variation.csv
#   5) 오답 정리          regret 상위 타겟과 실패 유형 분류
#                        -> worst_targets.csv, failure_kinds.csv
#   6) A4 보정 비교       none / pct / isotonic 으로 ridge all 을 각각 돌린다
#                        도구별 보정(cross-confidence)이 값을 하는지 본다
#
#   sbatch pipeline/run_eval.sh                                  # 기본 설정 evalA
#   CONFIG=../Linear_based/configs/myidea.yaml sbatch pipeline/run_eval.sh
#   sbatch pipeline/run_eval.sh --with-xgb --xgb-rep centred,pct  # 설정 위에 덧붙이기
#
# [설정]
#   무엇으로 돌릴지는 $CONFIG 한 곳에 적습니다 — Linear_based/configs/<이름>.yaml.
#   결과는 그 설정 이름대로 Linear_based/out/models/<이름>/ 에 쌓이고,
#   돌릴 때 쓴 설정 사본이 그 안에 config_used.yaml 로 같이 들어갑니다.
#   새 scoring function 을 시험하려면 configs/ 에 yaml 을 하나 더 만들면 됩니다.
#   뒤에 붙인 인자는 설정보다 뒤에 와서 설정을 덮습니다.
#
# 읽기는 $WORK(shared), 쓰기는 $OUT 이 가리키는 계열 폴더와 $SELF/logs.
set -u
SF=$sf_root/..                   # 저장소 루트
WORK=$SF/shared                  # 읽기: 공통 데이터·스크립트
SELF=$sf_root        # 로그는 이 폴더. 결과는 $OUT 이 가리키는 계열 폴더
PIPE=${PIPE:-$WORK/pipeline}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
CONFIG=${CONFIG:-$SF/Linear_based/configs/evalA.yaml}
CFGIO="$SF/shared/src/config_io.py"

[ -r "$CONFIG" ] || { echo "설정 파일이 없습니다: $CONFIG"; exit 1; }
NAME=$("$PY" "$CFGIO" "$CONFIG" --name) || { echo "설정을 읽지 못했습니다: $CONFIG"; exit 1; }
# 설정 이름이 곧 출력 폴더 이름입니다.
OUT=${OUT:-../Linear_based/out/models/$NAME}
mapfile -t CFGARGS < <("$PY" "$CFGIO" "$CONFIG" --argv)

NCPU=$(nproc)                     # export보다 먼저. nproc은 OMP_NUM_THREADS를 본다
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

for f in candidates_full.csv consensus_full.csv labels_full.csv; do
  [ -s "$WORK/full/$f" ] || { echo "없음: full/$f"; exit 1; }
done

echo "$NAME (job ${SLURM_JOB_ID:-?}) config=$CONFIG out=$OUT nproc=$NCPU node=$(hostname -s)"
date

mkdir -p "$SELF/$OUT"
# 돌릴 때 쓴 설정을 결과 옆에 남깁니다. 나중에 "무엇으로 돌렸나" 를 답할 수 있게.
"$PY" "$CFGIO" "$CONFIG" --dump > "$SELF/$OUT/config_used.yaml"

"$PY" "$PIPE/4_train_full.py" \
    "${CFGARGS[@]}" \
    --out "$SELF/$OUT" \
    "$@"
rc=$?
date
echo "rc=$rc  결과: $OUT"
[ $rc -eq 0 ] && ls -1 "$SELF/$OUT"
exit $rc
