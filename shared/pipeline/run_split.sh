#!/bin/bash
#SBATCH --job-name=split
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x.%j.out
#SBATCH --error=logs/slurm/%x.%j.err

# ── 경로 ────────────────────────────────────────────────────────────────
# 이 러너는 **이 폴더에서 제출**해야 합니다:  cd shared && sbatch pipeline/run_split.sh
# #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않으므로, --chdir 로 절대경로를 박는 대신
# 제출한 폴더가 곧 작업 폴더가 되는 기본 동작을 씁니다. --output 의 logs/ 도 그 기준입니다.
# (SLURM 은 로그 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.)
sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
# 저장소 바깥 경로는 저장소 루트의 paths.env 에서 읽습니다(paths.env.example 참고).
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi
#
# 후보 합본을 타겟별 CSV로 되살린다. **한 번만** 돌린다.
#
# 왜 따로 떼었나: 합본이 46만 행 x 88열이라 한 번 훑는 데 몇 분이 걸린다.
# 배열 작업 안에 넣으면 묶음마다 같은 파일을 다시 읽어 그만큼 곱해진다.
# 10묶음이면 10번, 40묶음이면 40번이다. 한 번 읽어 전부 만들어 두면 끝난다.
#
# 이미 있는 파일은 건너뛰므로 다시 돌려도 안전하다.
#
# 제출: Scoring_Function/shared/ 에서  sbatch pipeline/run_split.sh
set -u
WORK=$sf_root
FULL=$WORK/full
PY=${PY:-${SF_PY_LIGAND_SELECT}}

[ -s "$FULL/candidates_full.csv" ] || { echo "missing candidates_full.csv"; exit 1; }
mkdir -p "$FULL/cand"
echo "시작: $(ls $FULL/cand/*.csv 2>/dev/null | wc -l) / $(grep -c . $FULL/targets.txt)"
date
"$PY" "$WORK/pipeline/split_candidates.py" --in "$FULL/candidates_full.csv" \
    --out-dir "$FULL/cand" --targets "$FULL/targets.txt"
date
echo "끝: $(ls $FULL/cand/*.csv 2>/dev/null | wc -l) / $(grep -c . $FULL/targets.txt)"
