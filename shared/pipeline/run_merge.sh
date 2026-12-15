#!/bin/bash
#SBATCH --job-name=mrg
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd shared && sbatch pipeline/run_merge.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 타겟별 CSV를 합쳐 full/*_full.csv 를 만든다.
#
#   cons2  -> full/consensus2_full.csv   합의도 + contact-lDDT
#   struct -> full/structure_full.csv    물리 + 원소쌍
#   pock   -> full/pocket_full.csv       P2Rank 포켓 겹침
#
# 기본은 2026-10-06 개편으로 새로 생긴 이 셋만 합친다. candidates_full.csv 와
# labels_full.csv 는 이미 있으므로 다시 합치지 않는다. 필요하면 바꿔 쓴다.
#
#   sbatch pipeline/run_merge.sh
#   KINDS=cand,cons,lab,phys,cons2,struct,pock sbatch pipeline/run_merge.sh
#
# 쓰기는 $FULL 안에서만 한다.
set -u
WORK=$sf_root
FULL=$WORK/full
PY=${PY:-${SF_PY_LIGAND_SELECT}}
KINDS=${KINDS:-cons2,struct,pock}

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

echo "병합 (job ${SLURM_JOB_ID:-?}) kinds=$KINDS node=$(hostname -s)"
date

# 합치기 전에 몇 개가 모였는지 센다. 불완전한 집합을 조용히 합치면 그 뒤의
# 측정이 "타겟이 적어서 그렇다"는 것을 모른 채 나오므로, 기본은 거부한다.
N_ALL=$(grep -c . "$FULL/targets.txt")
SHORT=0
for d in cons2 struct pock; do
  n=$(ls "$FULL/$d"/*.csv 2>/dev/null | grep -v '\.part$' | wc -l)
  printf "  %-7s %5d / %d\n" "$d" "$n" "$N_ALL"
  [ "$n" -lt "$N_ALL" ] && SHORT=1
done
if [ "$SHORT" -eq 1 ] && [ "${FORCE:-0}" != "1" ]; then
  echo
  echo "거부: 타겟이 다 모이지 않았다. run_features.sh 를 이어서 돌려 끝내고 다시 합친다."
  echo "  일부만 합치려면 FORCE=1 sbatch pipeline/run_merge.sh  (측정 결과 해석에 주의)"
  exit 1
fi

"$PY" "$WORK/pipeline/merge_full.py" --full-dir "$FULL" --kinds "$KINDS"
rc=$?
date
if [ $rc -ne 0 ]; then
  echo "병합 실패 (rc=$rc)"
  exit $rc
fi

for f in consensus2_full.csv structure_full.csv pocket_full.csv; do
  [ -s "$FULL/$f" ] && printf "  %-24s %s  %s행\n" "$f" \
      "$(du -h "$FULL/$f" | cut -f1)" "$(( $(wc -l < "$FULL/$f") - 1 ))"
done
exit 0
