#!/bin/bash
#SBATCH --job-name=compare
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd analysis && sbatch pipeline/run_compare.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# analysis 한 판: 고정 분할 → 기준선 예측 → 채점 → 비교표 → 그림.
# 01~05 를 순서대로 돌린다. 앞 단계가 실패하면 거기서 멈춘다.
#
#   sbatch pipeline/run_compare.sh              # 전부
#   sbatch pipeline/run_compare.sh 345          # 3·4·5번만 (앞은 이미 있을 때)
#   sbatch pipeline/run_compare.sh 5            # 그림만 다시
#
# 2b(GNN 예측 가져오기)는 GNN 쪽을 고정 분할로 다시 돌린 뒤에만 된다.
# 없으면 건너뛰고 ②-고정 test 표만 빠진다 — 나머지는 그대로 난다.
#
# 읽기는 $WORK(shared)·$SF(다른 계열의 out), 쓰기는 $SELF/out 과 $SELF/logs 안에서만.
set -u
SF=$sf_root/..
WORK=$SF/shared                                   # 읽기: 공통 데이터
SELF=$SF/analysis                                 # 쓰기: 이 폴더의 out·logs
PIPE=${PIPE:-$SELF/pipeline}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
STEPS=${1:-12b345}

NCPU=$(nproc)                     # export보다 먼저. nproc은 OMP_NUM_THREADS를 본다
export OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU

[ -s "$WORK/full/consensus_full.csv" ] || { echo "없음: shared/full/consensus_full.csv"; exit 1; }
# 계별 표는 그 계열 폴더 아래에 있다: <기반모델>/out/models/<이름>/
for r in "Linear_based/out/models/evalA" "XGBoost_based/out/models/xgb"; do
  [ -s "$SF/$r/per_target_all.csv" ] || \
    { echo "없음: $r/per_target_all.csv — run_eval.sh / run_xgb.sh 먼저"; exit 1; }
done

echo "compare (job ${SLURM_JOB_ID:-?}) steps=$STEPS nproc=$NCPU node=$(hostname -s)"
date

run() {  # run <번호> <설명> <명령...>
  case "$STEPS" in *"$1"*) ;; *) echo "[$1] 건너뜀 — $2"; return 0 ;; esac
  echo; echo "[$1] $2"
  "${@:3}" || { echo "[$1] 실패 (rc=$?)"; exit 1; }
}

# ① 고정 분할을 한 파일로 못박는다 — dev 3,680 / test 923, eligible 3,595
run 1 "고정 분할" \
    "$PY" "$PIPE/01_freeze_split.py"

# ② 기준선: 주머니 합의 lig_SCRMSD. 낮을수록 좋고, 결측은 뒤집기 전에 최댓값으로
#    채운다 — eval_core.baselines() 와 같은 순서라야 수치가 맞는다.
run 2 "기준선 예측" \
    "$PY" "$PIPE/02_make_predictions_from_feature.py" \
        --column cons_ligscrmsd_pocket_mean_all \
        --name consensus_lig_SCRMSD_pocket \
        --lower-is-better --fillna max

# ②b GNN 이 고정 분할로 낸 예측을 규격으로 가져온다.
#     GNN 쪽 run_frozen_split -> run_train_frozen -> run_eval_frozen 이 먼저다.
GNN_EVAL=$SF/GNN_based/out/evaluate_ranking_frozen
if [ -d "$GNN_EVAL" ]; then
  run 2b "GNN 예측 가져오기" \
      "$PY" "$PIPE/02b_import_gnn_predictions.py" --eval-dir "$GNN_EVAL"
else
  echo "[2b] 건너뜀 — $GNN_EVAL 이 없다 (GNN 재학습 전)"
fi

# ③ 규격에 맞는 예측을 하나의 분할·하나의 자로 채점.
#    두 번 돈다. all 은 채점기 검증과 4,603계 판, test 는 ②-고정 test 판에 쓴다.
run 3 "채점 (전체)" \
    "$PY" "$PIPE/03_score_predictions.py" --which all --missing ligand_rmsd
run 3 "채점 (고정 test)" \
    "$PY" "$PIPE/03_score_predictions.py" --which test --missing ligand_rmsd

# ④ 세 범위의 비교표 + 짝지은 부트스트랩 구간
run 4 "비교표" \
    "$PY" "$PIPE/04_compare.py"

# ⑤ 그림 6장 + 같은 수치의 CSV
run 5 "그림" \
    "$PY" "$PIPE/05_figures.py"

echo; date
echo "결과: out/compare/ · out/figures/"
ls -1 "$SELF/out/figures"/*.png 2>/dev/null | sed 's#.*/#  #'
