#!/bin/bash
# 전체 실행의 묶음 하나. $FULL/chunk_<N>.txt에 적힌 모든 타겟에 대해
# feature(parse_candidates + consensus)와 단백질 label(score_vs_gt)을 계산한다.
#
#   run_full_features.sh 3        # chunk_3.txt
#   run_full_features.sh test     # chunk_test.txt (동작 확인용)
#   (sbatch --array 로 돌리면 묶음 번호를 SLURM_ARRAY_TASK_ID에서 가져온다)
#
# 이어서 돌릴 수 있다. 출력이 이미 있는 단계는 건너뛴다. 모든 출력은 .part
# 이름으로 쓰고 성공했을 때만 이름을 바꾸므로, 작업이 쓰는 도중에 죽어도
# 반쯤 쓰다 만 파일이 완성본처럼 남지 않는다.
# distill_results 와 target/final/systems 만 읽고, 쓰기는 전부 $FULL 안에서만 한다.
set -u
WORK=$sf_root
FULL=$WORK/full
LOGS=${LOGS:-$WORK/logs/targets}   # 타겟별 실행 로그
FAILDIR=${FAILDIR:-$WORK/logs/failed}
DISTILL=${SF_DISTILL_ROOT}/distill_results
SYS=${SF_DISTILL_ROOT}/target/final/systems
PY=${PY:-${SF_PY_LIGAND_SELECT}}
PIPE=${PIPE:-$WORK/pipeline}   # 기본값이 2세대(shared/pipeline)다. 동결한 1세대는 ../../Linear_based/legacy_1st_gen
NPROC=${NPROC:-32}
MAX_SEED=${MAX_SEED:-5}
MAX_CHAIN_TIES=${MAX_CHAIN_TIES:-24}

CHUNK=${1:-${SLURM_ARRAY_TASK_ID:-}}
[ -n "$CHUNK" ] || { echo "usage: $0 <chunk index|test>"; exit 1; }
LIST="$FULL/chunk_${CHUNK}.txt"
[ -f "$LIST" ] || { echo "missing $LIST"; exit 1; }

mkdir -p "$FULL/cand" "$FULL/cons" "$FULL/lab" "$LOGS" "$FAILDIR"
FAILED="$FAILDIR/${SLURM_JOB_NAME:-run}_${CHUNK}.txt"
: > "$FAILED"
echo "chunk $CHUNK: $(grep -c . "$LIST") targets   procs $NPROC   max-seed $MAX_SEED"
echo "python: $PY"
"$PY" -c "import numpy" || { echo "numpy missing in $PY"; exit 1; }

run_one() {
  t="$1"
  c="$FULL/cand/$t.csv"; s="$FULL/cons/$t.csv"; l="$FULL/lab/$t.csv"

  if [ ! -s "$c" ]; then
    if "$PY" "$PIPE/1_parse_candidates.py" "$DISTILL/$t" -o "$c.part" \
         --arrays --decode-2d --max-seed "$MAX_SEED" \
         --report "$FULL/cand/$t.report.json" \
         > "$LOGS/$t.parse.log" 2>&1 && [ -s "$c.part" ]; then
      mv "$c.part" "$c"
    else
      rm -f "$c.part"; echo "PARSE_FAIL $t" >> "$FAILED"; return 0
    fi
  fi

  if [ ! -s "$s" ]; then
    if "$PY" "$PIPE/2_consensus.py" --candidates "$c" -o "$s.part" --lddt \
         --report "$FULL/cons/$t.report.json" \
         > "$LOGS/$t.cons.log" 2>&1 && [ -s "$s.part" ]; then
      mv "$s.part" "$s"
    else
      rm -f "$s.part"; echo "CONS_FAIL $t" >> "$FAILED"
    fi
  fi

  if [ ! -s "$l" ]; then
    if "$PY" "$PIPE/3_score_vs_gt.py" --gt-dir "$SYS/$t" --candidates "$c" \
         -o "$l.part" --report "$FULL/lab/$t.report.json" \
         --max-chain-ties "$MAX_CHAIN_TIES" \
         > "$LOGS/$t.lab.log" 2>&1 && [ -s "$l.part" ]; then
      mv "$l.part" "$l"
    else
      rm -f "$l.part"; echo "LAB_FAIL $t" >> "$FAILED"
    fi
  fi
}
export -f run_one
export WORK FULL LOGS FAILDIR DISTILL SYS PY MAX_SEED MAX_CHAIN_TIES FAILED

date
grep . "$LIST" | xargs -P "$NPROC" -I{} bash -c 'run_one "$@"' _ {}
date

n=0; nc=0; ns=0; nl=0
while read -r t; do
  [ -z "$t" ] && continue
  n=$((n+1))
  [ -s "$FULL/cand/$t.csv" ] && nc=$((nc+1))
  [ -s "$FULL/cons/$t.csv" ] && ns=$((ns+1))
  [ -s "$FULL/lab/$t.csv" ]  && nl=$((nl+1))
done < "$LIST"
echo "done: cand $nc/$n  cons $ns/$n  lab $nl/$n"
if [ -s "$FAILED" ]; then
  echo "failures ($(wc -l < "$FAILED")):"; sort "$FAILED" | awk '{print $1}' | uniq -c
fi
exit 0
