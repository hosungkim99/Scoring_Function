#!/bin/bash
#SBATCH --job-name=casp17
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd shared && sbatch pipeline/run_casp17.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 제출: Scoring_Function/shared/ 에서  sbatch pipeline/run_casp17.sh
# (로그인 노드에서 직접 실행하지 말 것. 계산은 전부 SLURM으로 돌린다)
# CASP17 리간드 타겟을 저장된 scoring function으로 채점한다.
#
# 정답 구조가 아직 공개되지 않은 타겟이므로 **채점 결과를 지금 고정 저장**하고,
# 정답이 공개되면 그때 맞춰본다(전향적 검증). 그래서 어느 모델 파일로 언제
# 채점했는지를 picks_<날짜>.csv 와 run_info.json 에 함께 남긴다.
#
#   run_casp17.sh                 기본 타겟 목록, seed 1~5 (학습과 같은 조건)
#   MAX_SEED=0 run_casp17.sh      seed 제한 없이 가능한 후보 전부
#   TARGETS="T2411 T2412" run_casp17.sh
#
# 읽기: $SF_TARGETS_ROOT (CASP17 타겟 모음, 읽기만)
# 쓰기: Scoring/out/casp17/ 만
set -u
WORK=$sf_root
TGT=${TGT:-${SF_TARGETS_ROOT}}
OUT=${OUT:-$WORK/out/casp17}
PY=${PY:-${SF_PY_LIGAND_SELECT}}
PIPE=${PIPE:-$WORK/pipeline}   # 기본값이 2세대(shared/pipeline)다. 동결한 1세대는 ../../Linear_based/legacy_1st_gen
MODEL=${MODEL:-$WORK/out/models/model_ligand_20.json}
MAX_SEED=${MAX_SEED:-5}
VARIANT=${VARIANT:-af3_msa}
MODELS=${MODELS:-af3,bt2,of3,pt2}   # 학습에 쓴 네 종류만
TARGETS=${TARGETS:-"T2409 T2410 T2411 T2412 T2413 T2413v1 T2414 T2414v1 T2451 T2455"}

mkdir -p "$OUT"
STAMP=$(date +%Y%m%d)
PICKS="$OUT/picks_${STAMP}.csv"
echo "target,candidate_id,model,seed,sample,score,n_candidates" > "$PICKS"

for t in $TARGETS; do
  [ -d "$TGT/$t/results" ] || { echo "$t: results 없음, 건너뜀"; continue; }
  raw="$OUT/raw_$t.csv"; cand="$OUT/cand_$t.csv"
  cons="$OUT/cons_$t.csv"; sc="$OUT/scores_$t.csv"

  if [ ! -s "$raw" ]; then
    "$PY" "$PIPE/1_parse_candidates.py" "$TGT/$t" -o "$raw.part" \
        --arrays --decode-2d --max-seed "$MAX_SEED" \
        --report "$OUT/raw_$t.report.json" > "$OUT/log_$t.parse.txt" 2>&1 \
      && mv "$raw.part" "$raw" \
      || { echo "$t: 파싱 실패 (로그: $OUT/log_$t.parse.txt)"; rm -f "$raw.part"; continue; }
  fi

  "$PY" "$WORK/pipeline/filter_candidates.py" --in "$raw" --out "$cand" \
      --variant "$VARIANT" --models "$MODELS"       || { echo "$t: 거르기 실패"; continue; }

  [ -s "$cons" ] || "$PY" "$PIPE/2_consensus.py" --candidates "$cand" \
      -o "$cons" --ligand-only --report "$OUT/cons_$t.report.json" \
      > "$OUT/log_$t.cons.txt" 2>&1 \
    || { echo "$t: 합의도 실패 (로그: $OUT/log_$t.cons.txt)"; continue; }

  "$PY" "$PIPE/5_score_candidates.py" --model "$MODEL" \
      --candidates "$cand" --consensus "$cons" -o "$sc" \
      > "$OUT/log_$t.score.txt" 2>&1 \
    || { echo "$t: 채점 실패 (로그: $OUT/log_$t.score.txt)"; continue; }

  # 1등만 뽑아 한 파일에 모은다
  "$PY" - "$sc" "$t" >> "$PICKS" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
top = min(rows, key=lambda r: int(r["rank"]))
print("%s,%s,%s,%s,%s,%s,%s" % (sys.argv[2], top["candidate_id"], top["model"],
                                top["seed"], top["sample"], top["score"],
                                top["n_candidates"]))
EOF
  echo "$t 완료: $(wc -l < "$cand") 행 -> $sc"
done

"$PY" - "$MODEL" "$PICKS" "$OUT/run_info.json" "$MAX_SEED" "$VARIANT" <<'EOF'
import json, sys, time, hashlib
model_path, picks, out, max_seed, variant = sys.argv[1:6]
m = json.load(open(model_path, encoding="utf-8"))
blob = open(model_path, "rb").read()
json.dump({
    "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "model_file": model_path,
    "model_created": m.get("created"),
    "model_sha256": hashlib.sha256(blob).hexdigest(),
    "model_features": [f["name"] for f in m["features"]],
    "model_cv_success": m.get("cv_success"),
    "max_seed": int(max_seed), "msa_variant": variant,
    "generators_kept": __import__("os").environ.get("MODELS", "af3,bt2,of3,pt2"),
    "picks_file": picks,
    "note": "정답 구조가 공개되기 전에 고정한 채점 결과. 공개 시 이 파일의 "
            "picks와 대조한다.",
}, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("기록: %s" % out)
EOF

echo
echo "=== 고정된 선택 (picks) ==="
cat "$PICKS"
exit 0
