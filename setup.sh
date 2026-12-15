#!/bin/bash
# 새로 받은 저장소를 쓸 수 있게 준비합니다. 계산은 하지 않습니다.
#
#   bash setup.sh
#
# 하는 일 두 가지
#   1) 러너가 쓰는 로그 폴더를 만듭니다.
#      SLURM 은 --output 의 폴더를 만들어 주지 않습니다. 없으면 작업이 바로 죽습니다.
#      logs/ 는 깃에서 빠지므로(.gitignore) 받은 직후에는 없습니다.
#   2) paths.env 가 없으면 본보기를 복사합니다. 값은 직접 채워야 합니다.
#
# 러너는 **각 서브프로젝트 폴더에서** 제출합니다:
#   cd XGBoost_based && sbatch pipeline/03_train/shell/40_run_ladder.sh
set -eu
cd "$(dirname "$0")"

echo "로그 폴더를 만듭니다."
# 러너의 #SBATCH --output 에서 폴더를 읽어옵니다. 러너가 늘어도 이 목록을 고칠 필요가 없습니다.
made=0
for sub in */; do
  sub="${sub%/}"
  [ -d "$sub" ] || continue
  dirs=$(find "$sub" -name '*.sh' -not -path '*/out/*' -not -path '*/envs/*' -print0 2>/dev/null \
         | xargs -0 -r grep -h '^#SBATCH --output=' 2>/dev/null \
         | sed 's/.*--output=//' | xargs -r -n1 dirname | sort -u)
  for d in $dirs; do
    case "$d" in /*) continue ;; esac      # 절대경로는 건너뜁니다
    if [ ! -d "$sub/$d" ]; then mkdir -p "$sub/$d"; echo "  만듦  $sub/$d"; made=$((made+1)); fi
  done
done
[ "$made" -eq 0 ] && echo "  이미 다 있습니다."

echo
# shared/full/ 은 파이프라인이 만드는 3.9 GB 중간 산출물 자리입니다. 깃에서 빠지므로
# (.gitignore 의 full/) 받은 직후에는 없습니다. 빈 폴더라도 미리 만들어 둡니다 --
# Linear_based/full 심링크가 여기를 가리키고 있어서, 없으면 끊어진 링크로 보입니다.
if [ ! -d shared/full ]; then
  mkdir -p shared/full
  echo "shared/full/ 을 만들었습니다 (비어 있음)."
  echo "  내용은 shared/pipeline/run_merge.sh 가 채웁니다. 원본 타깃 경로는 paths.env 에."
fi

echo
if [ -f paths.env ]; then
  echo "paths.env 가 이미 있습니다. 건드리지 않습니다."
else
  cp paths.env.example paths.env
  echo "paths.env 를 만들었습니다 — **값을 직접 채우세요.**"
  echo "  외부 입력(데이터 루트·외부 도구·파이썬 환경) 경로입니다. 채우지 않으면"
  echo "  '/__unset_SF_...__' 같은 경로로 분명히 멈춥니다."
fi
