"""실제 위성(S2 10m / PlanetScope 3m) vs SkySat GT 교차 검증 - 공통 설정"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = PATHS.PROJECT_ROOT
SKY = PROJECT / "experiments" / "skysat_grid_analysis"      # 이전 실험 (선정 필지, SkySat GT)
RESULTS = PATHS.exp_results("real_satellite_validation")
DATA, OUT, FIG = ROOT / "data", RESULTS / "output", RESULTS / "figures"
ENV_FILE = PATHS.ENV_FILE
FIELDS_GEOJSON = PATHS.FARMMAP_RAW / "farmmap2026_anseong_seoun.geojson"
SELECTION = SKY / "data" / "selection.csv"                  # 60필지 + SkySat 촬영 시각
GT_DIR = SKY / "data" / "skysat_idx"                        # <fid>/<index>.tif (SkySat 0.5m, EPSG:4326)
UTM_EPSG = 32652
CRS = f"EPSG:{UTM_EPSG}"
DAYS = 2                    # 날짜 허용 범위 (±일). 10월 수확기 영향 때문에 확장하지 않음
BUFFER_M = 100.0            # 필지 bbox 바깥 여유 버퍼 (S2 윈도)
INDICES = ["ndvi", "gndvi", "msavi", "osavi", "savi"]   # SkySat·S2·PS 4밴드(B,G,R,NIR) 공통
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
SCL_BAD = (0, 1, 3, 8, 9, 10, 11)   # nodata, 포화/결함, 구름그림자, 구름(중/고), 얇은 구름, 눈
