#!/usr/bin/env bash
# 사용법: ./run.sh [작물폴더명] [main.py run 추가 옵션...]
#   ./run.sh                      # 콩, 전체 지역·필지
#   ./run.sh 콩 --region 충북_충주시 --n 6
#   ./run.sh 콩 --year 2025 --plot
# 그래프는 python main.py plots (python main.py -h)
cd "$(dirname "$0")" || exit 1
export PYTHONIOENCODING=utf-8

CROP="${1:-콩}"
[ $# -gt 0 ] && shift

python main.py run --data-crop "$CROP" "$@"
