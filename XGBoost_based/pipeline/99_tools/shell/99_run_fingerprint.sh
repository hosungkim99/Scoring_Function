#!/bin/bash
#SBATCH --job-name=fingerprint
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/99_tools/fingerprint_%j.out
#SBATCH --error=logs/99_tools/fingerprint_%j.err

# 회귀 지문을 뜨거나 비교합니다.
#
# [경로를 쓰지 않는 러너]
#   #SBATCH 줄에서 SLURM 은 쉘 변수를 확장하지 않습니다. 그래서 --chdir 로 절대경로를
#   박는 대신, **제출한 디렉터리가 곧 작업 디렉터리**인 기본 동작을 씁니다.
#   따라서 반드시 XGBoost_based/ 에서 제출해야 합니다:
#       cd XGBoost_based && sbatch pipeline/99_tools/shell/99_run_fingerprint.sh --phase 5
#   --output 의 logs/99_tools/ 는 SLURM 이 만들어 주지 않으므로 미리 있어야 합니다.
#
# 뒤에 붙인 인자는 그대로 전달됩니다 (--phase N / --compare A --against B).

set -euo pipefail

sf_root="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -f "$sf_root/../paths.env" ]; then set -a; . "$sf_root/../paths.env"; set +a; fi

# 제출 위치를 확인합니다. 틀리면 조용히 엉뚱한 곳에 쓰지 않고 멈춥니다.
if [ ! -f pipeline/99_tools/fingerprint.py ]; then
  echo "[오류] XGBoost_based/ 에서 제출해야 합니다. 지금 위치: $(pwd)" >&2
  exit 1
fi

PY="${SF_PY_LIGAND_SELECT:-python3}"
echo "[정보] 파이썬: $("$PY" -c 'import sys;print(sys.version.split()[0], sys.executable)')"
"$PY" pipeline/99_tools/fingerprint.py "$@"
