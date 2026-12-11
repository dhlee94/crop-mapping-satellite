"""안성 라벨변경 파일(changed.geojson)에서 기존 분석 세트(서운)에 없는 필지의 AOI 생성 (2025, 2026 영상 추출용)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import json, pandas as pd
from collections import Counter
FM = str(PATHS.FARMMAP_RAW); WK = str(PATHS.FARMMAP_WORK)
def load(f):
    d = json.load(open(f, encoding="utf-8"))["features"]
    for x in d: x["properties"] = {k.lower(): v for k, v in x["properties"].items()}
    return {x["properties"]["uid"]: x for x in d}
a = load(FM + r"\farmmap2025db_anseong_paddy_upland_changed.geojson")
b = load(FM + r"\farmmap2026_anseong_paddy_upland_changed.geojson")
m = pd.read_csv(WK + r"\farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")
have = set(m[m.region == "안성 서운"].field_id)
new = [u for u in b if u not in have]
print("신규", len(new), Counter(b[u]["properties"]["stdg_addr"] for u in new).most_common(8))
print("in_target", Counter(b[u]["properties"].get("in_target") for u in new))
rows = []
for yr, src in ((2025, a), (2026, b)):
    feats = [{"type": "Feature", "properties": {"field_id": u, "region": "안성 변경", "crop": src[u]["properties"]["clsf_nm"], "year_season": f"{yr}_5-10"},
              "geometry": src[u]["geometry"]} for u in new]
    name = f"aoi_anseong_chg_{yr}"
    json.dump({"type": "FeatureCollection", "name": name, "features": feats}, open(WK + rf"\{name}.geojson", "w", encoding="utf-8"), ensure_ascii=False)
for u in new:
    p25, p26 = a[u]["properties"], b[u]["properties"]
    rows.append({"field_id": u, "label_2025": p25["clsf_nm"], "label_2026": p26["clsf_nm"], "area_2025_m2": p25["area"], "area_2026_m2": p26["area"],
                 "addr": p26["stdg_addr"], "flight_2025_db": p25.get("flight_ymd"), "flight_2026_db": p26.get("flight_ymd")})
pd.DataFrame(rows).to_csv(WK + r"\anseong_chg_meta.csv", index=False, encoding="utf-8-sig")
