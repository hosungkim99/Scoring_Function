#!/bin/bash
#SBATCH --job-name=feat
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd shared && sbatch pipeline/run_features.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 타겟 하나에 대해 feature 세 묶음을 순서대로 계산한다.
#
#   2_consensus.py          합의도 + contact-lDDT   -> cons2/<타겟>.csv
#   6_structure_features.py 물리 + 원소쌍 + 접촉잔기 -> struct/<타겟>.csv (+ .residues.tsv)
#   7_pocket.py             P2Rank 포켓 겹침         -> pock/<타겟>.csv
#
# 순서가 있다. 7_pocket은 합의도의 medoid(대표 구조)와 구조 단계의 접촉 잔기를
# 둘 다 쓴다. 구조 파일을 읽는 것은 앞의 둘뿐이고, 7_pocket은 대표 구조 하나에만
# P2Rank를 돌린다.
#
# 왜 한 작업에 묶었나:
#   2026-10-06 측정에서 이 파이프라인의 상한이 **공유 저장소 읽기**임이 드러났다.
#   작업자를 5명에서 91명으로 18배 늘렸는데 처리량은 분당 10 -> 19개로 2배도
#   오르지 않았다. 타겟마다 구조 파일 100개를 여는 것이 병목이다. 그래서 읽는
#   횟수를 줄이는 것이 전부다 -- 물리·원소쌍·접촉잔기를 한 스크립트로 합쳐
#   네 번 읽을 것을 두 번으로 줄였다.
#
# CPU 수에 주의:
#   GNU nproc은 OMP_NUM_THREADS를 존중한다. 그래서 nproc을 export보다 **먼저**
#   부른다. 순서를 바꾸면 32코어 작업이 1코어로 돈다(실제로 겪었다).
#
# 이어서 돌릴 수 있다. 각 단계는 출력이 이미 있으면 건너뛴다.
#
# 제출: Scoring_Function/shared/ 에서 번호를 바꿔 가며 여러 번.
#   sbatch pipeline/run_features.sh 0 4
#   sbatch pipeline/run_features.sh 1 4
#   sbatch pipeline/run_features.sh 2 4
#   sbatch pipeline/run_features.sh 3 4
#
# 읽기: $FULL/cand (내 것), distill_results (공용, 구조·SMILES 읽기만),
#       models/p2rank (공용, 실행만)
# 쓰기: $FULL/cons2, $FULL/struct, $FULL/pock, $WORK/logs 만
set -u
WORK=$sf_root
FULL=$WORK/full
PIPE=${PIPE:-$WORK/pipeline}
DISTILL=${SF_DISTILL_ROOT}/distill_results
PRANK=${PRANK:-${SF_P2RANK_BIN}}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
FAILDIR=${FAILDIR:-$WORK/logs/failed}

NCPU=$(nproc)                     # export보다 먼저. nproc은 OMP_NUM_THREADS를 본다
NPROC=${NPROC:-$NCPU}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

IDX=${1:-0}
NTASK=${2:-1}
[ -s "$FULL/targets.txt" ] || { echo "missing targets.txt"; exit 1; }
mkdir -p "$FULL/cons2" "$FULL/struct" "$FULL/pock" "$FAILDIR"
FAILED="$FAILDIR/feat_${IDX}.txt"
: > "$FAILED"
MINE="$FULL/struct/_mine_${IDX}.txt"
awk -v n="$NTASK" -v i="$IDX" 'NF && (NR-1) % n == i' "$FULL/targets.txt" > "$MINE"
MY_N=$(grep -c . "$MINE")
MY_DONE=0
while read -r t; do [ -s "$FULL/pock/$t.csv" ] && MY_DONE=$((MY_DONE+1)); done < "$MINE"
echo "작업 $IDX/$NTASK (job ${SLURM_JOB_ID:-?}): 내 몫 $MY_N개 중 이미 완료 $MY_DONE개, 남은 $((MY_N-MY_DONE))개  nproc=$NCPU procs=$NPROC node=$(hostname -s)"
date

run_one() {
  t="$1"
  c="$FULL/cand/$t.csv"
  [ -s "$c" ] || { echo "NO_CAND $t" >> "$FAILED"; return 0; }

  # 1) 합의도 + contact-lDDT
  o="$FULL/cons2/$t.csv"
  if [ ! -s "$o" ]; then
    if "$PY" "$PIPE/2_consensus.py" --candidates "$c" -o "$o.part" --ligand-only \
         --report "$FULL/cons2/$t.report.json" > "$FULL/cons2/$t.log" 2>&1 \
       && [ -s "$o.part" ]; then
      mv "$o.part" "$o"; rm -f "$FULL/cons2/$t.log"
    else
      rm -f "$o.part"; echo "CONS_FAIL $t" >> "$FAILED"; return 0
    fi
  fi

  # 2) 물리 + 원소쌍 + 접촉 잔기
  o="$FULL/struct/$t.csv"
  if [ ! -s "$o" ]; then
    if "$PY" "$PIPE/6_structure_features.py" --candidates "$c" -o "$o.part" \
         --residues "$FULL/struct/$t.residues.tsv" --distill-dir "$DISTILL" \
         --report "$FULL/struct/$t.report.json" > "$FULL/struct/$t.log" 2>&1 \
       && [ -s "$o.part" ]; then
      mv "$o.part" "$o"; rm -f "$FULL/struct/$t.log"
    else
      rm -f "$o.part"; echo "STRUCT_FAIL $t" >> "$FAILED"; return 0
    fi
  fi

  # 3) 포켓. 앞의 둘이 있어야 돈다
  o="$FULL/pock/$t.csv"
  if [ ! -s "$o" ]; then
    if "$PY" "$PIPE/7_pocket.py" --candidates "$c" \
         --consensus "$FULL/cons2/$t.csv" \
         --residues "$FULL/struct/$t.residues.tsv" \
         -o "$o.part" --prank "$PRANK" --tmp "$FULL/pock/_prank" \
         --report "$FULL/pock/$t.report.json" > "$FULL/pock/$t.log" 2>&1 \
       && [ -s "$o.part" ]; then
      mv "$o.part" "$o"; rm -f "$FULL/pock/$t.log"
    else
      rm -f "$o.part"; echo "POCK_FAIL $t" >> "$FAILED"
    fi
  fi
}
export -f run_one
export FULL PIPE DISTILL PRANK PY FAILED
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
export NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS

grep . "$MINE" | xargs -P "$NPROC" -I{} bash -c 'run_one "$@"' _ {}
date

n=$(grep -c . "$MINE"); a=0; b=0; cc=0
while read -r t; do
  [ -s "$FULL/cons2/$t.csv" ]  && a=$((a+1))
  [ -s "$FULL/struct/$t.csv" ] && b=$((b+1))
  [ -s "$FULL/pock/$t.csv" ]   && cc=$((cc+1))
done < "$MINE"
rm -f "$MINE"
echo "작업 $IDX: 합의도 $a/$n  구조 $b/$n  포켓 $cc/$n"
if [ -s "$FAILED" ]; then
  echo "실패 $(wc -l < "$FAILED")건:"; sort "$FAILED" | awk '{print $1}' | uniq -c
fi
exit 0
