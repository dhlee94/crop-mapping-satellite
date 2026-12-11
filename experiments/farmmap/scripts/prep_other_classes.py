"""2026 DB 에서 논/밭이 아닌 클래스(과수/시설/비경지/인삼) 필지 AOI 생성 (2026 영상 추출용). 2026 중복 UID 제외."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import json
from collections import Counter
from pathlib import Path

FM = PATHS.FARMMAP_RAW
W = PATHS.FARMMAP_WORK
REG = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}
for reg, kr in REG.items():
    f = next(FM.glob(f"farmmap2026*{reg}*.geojson"))
    feats = json.load(open(f, encoding="utf-8"))["features"]
    for ft in feats:
        ft["properties"] = {k.lower(): v for k, v in ft["properties"].items()}
    cnt = Counter(ft["properties"]["uid"] for ft in feats)
    out = [{"type": "Feature", "properties": {"field_id": ft["properties"]["uid"], "region": kr, "crop": ft["properties"]["clsf_nm"], "year_season": "2026_5-10"},
            "geometry": ft["geometry"]}
           for ft in feats if ft["properties"]["clsf_nm"] not in ("논", "밭") and cnt[ft["properties"]["uid"]] == 1]
    name = f"aoi_other_{reg}_2026"
    json.dump({"type": "FeatureCollection", "name": name, "features": out}, open(W / f"{name}.geojson", "w", encoding="utf-8"), ensure_ascii=False)
    print(kr, len(out), dict(Counter(o["properties"]["crop"] for o in out)))
