"""실험 공통 설정."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = PATHS.PROJECT_ROOT
ENV_FILE = PATHS.ENV_FILE
DATA = ROOT / "data"
RESULTS = PATHS.exp_results("skysat_grid_analysis")   # output*/, figures*/, report*.md (이동 후 outputs/ 로)
FARMMAP_RESULT_CSV = PATHS.FARMMAP_OUT / "필지별_결과_해남_안성.csv"
FARMMAP_WORK = PATHS.FARMMAP_WORK
S2FIELDS_PARENT = PATHS.S2FIELDS_PARENT
import os
SET = os.environ.get("SKY_SET", "")          # "" = 기본 60필지, "flagged" = 라벨-특성 불일치 23필지
_S = f"_{SET}" if SET else ""
SEL = DATA / f"selection{_S}.csv"
OUT = RESULTS / f"output{_S}"
FIG = RESULTS / f"figures{_S}"

# AOI 이름 -> (AOI geojson, 2026 필지 geojson)
AOIS = {
    "haenam_sani": (PATHS.FARMMAP_RAW / "aoi_haenam_sani.geojson",
                    PATHS.FARMMAP_RAW / "farmmap2026_haenam_sani.geojson"),
    "anseong_seoun": (PATHS.FARMMAP_RAW / "aoi_anseong_seoun.geojson",
                      PATHS.FARMMAP_RAW / "farmmap2026_anseong_seoun.geojson"),
}
START, END = "2026-04-01", "2026-10-31"
SKYSAT_PRODUCTS_PREFERRED = ("satfarm_skysat_ndvi1", "satfarm_render_visual_png")

# 비교할 격자 해상도(m): S2 10m, PlanetScope 3m, S2 20m 밴드, 30m(Landsat급)
GRID_SIZES = [3, 10, 20, 30]
UTM_EPSG = 32652  # 안성/해남 모두 UTM 52N. 실제 분석은 SkySat 래스터 native CRS 사용
SELECT = {"anseong_seoun": 60, "haenam_sani": 10}
