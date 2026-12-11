#!/bin/bash
export PYTHONIOENCODING=utf-8
# 프로젝트 루트: configs/paths.py 가 보일 때까지 상위로 올라간다 (폴더 깊이에 의존하지 않음)
ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")" && { pwd -W 2>/dev/null || pwd; })}"
while [ ! -f "$ROOT/configs/paths.py" ] && [ "$ROOT" != "/" ] && [ "$ROOT" != "${ROOT%/*}" ]; do ROOT="${ROOT%/*}"; done
[ -f "$ROOT/configs/paths.py" ] || { echo "프로젝트 루트를 찾지 못함 (PROJECT_ROOT 지정 필요)" >&2; exit 1; }
PY="${PY:-$ROOT/.venv/Scripts/python.exe}"
WORK="${FARMMAP_WORK:-$ROOT/data/interim/farmmap/work}"
# EE_PROJECT: 환경변수 또는 프로젝트 루트 .env 에서 읽는다 (코드에 ID를 두지 않는다)
EE_PROJECT="${EE_PROJECT:-$(sed -n 's/^EE_PROJECT=//p' "$ROOT/.env" 2>/dev/null | head -1 | tr -d '\r')}"
[ -n "$EE_PROJECT" ] || { echo "EE_PROJECT 미설정: 환경변수 또는 루트 .env 에 EE_PROJECT=... 를 넣으세요" >&2; exit 1; }
cd "$ROOT"
for y in 2025 2026; do
 for r in anseong_seoun haenam_sani; do
  echo "=== $r $y $(date +%T)"
  "$PY" -m s2fields.gee --project "$EE_PROJECT" --geojson "$WORK/aoi_${r}_${y}.geojson" --start $y-05-01 --end $y-11-01 --max-cloud 100 --limit 500 --stats-only --out "$WORK/stats" || echo "FAILED $r $y"
 done
done
echo ALLDONE $(date +%T)
