"""프로젝트 경로 단일 출처.

* 코드 안에 절대경로(C:\\Users\\...)나 `parents[N]` 같은 깊이 의존 경로를 쓰지 말고 여기서 가져온다.
* 폴더 배치가 바뀌면 이 파일의 값만 바꾼다.
* 프로젝트 루트는 환경변수 PROJECT_ROOT 로 바꿀 수 있고, 일부 항목은 개별 환경변수로도 덮어쓸 수 있다.

사용 (깊이와 무관하게 동작하는 부트스트랩, 스크립트 맨 위):

    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
    from configs import paths as PATHS
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT") or Path(__file__).resolve().parents[1]).resolve()


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


R = PROJECT_ROOT

# ── 설정·비밀 ────────────────────────────────────────────────
ENV_FILE = R / ".env"                                   # 통합 .env (git 제외)

# ── 코드 위치 (sys.path 보정·진단용) ─────────────────────────────
ANALYSIS_DIR = R / "src"
S2FIELDS_PARENT = R / "src"
CROPPHEN_PARENT = R / "src"
SENTINEL2_SCRIPTS = R / "experiments" / "sentinel2" / "scripts"
CROPLLM_PARENT = R / "src"                                 # cropllm 패키지가 들어 있는 폴더
LLM_PHENOLOGY_DIR = R / "experiments" / "llm_phenology"
LLM_PADDY_DIR = R / "experiments" / "llm_phenology" / "paddy"
KMA_CODE_DIR = R / "src" / "kma_weather"
EXPERIMENTS_DIR = R / "experiments"

# ── 원본 입력 (data/raw) ─────────────────────────────────────
FIELDS_DIR = _env("FUSION_CROP_DIR", R / "data" / "raw" / "필지 지역_작물")      # 지역×작물 필지 geojson -> R/"data"/"raw"/...
CLEANED_SOY_DIR = R / "data" / "raw" / "cleaned_soy_geojson"
FARMMAP_RAW = R / "data" / "raw" / "farmmap"                             # FarmMap geojson(aoi_*, farmmap2025db_*, farmmap2026_*) -> R/"data"/"raw"/"farmmap"
KMA_RAW_DIR = R / "data" / "raw" / "kma"

# ── 중간 데이터 (data/interim, data/cache) ──────────────────────
FARMMAP_WORK = R / "data" / "interim" / "farmmap" / "work"
FARMMAP_WORK_ALL = R / "data" / "interim" / "farmmap" / "work_all"
S2_DATA_STATS = _env("S2_DATA_DIR", R / "data" / "interim" / "sentinel2" / "data_stats")
S2_PIXELMATCH_DIR = _env("S2_PIXELMATCH_DIR", R / "data" / "interim" / "sentinel2")     # pixelmatch*/ 의 부모 -> data/interim/sentinel2
FUSION_OUTPUT = _env("FUSION_OUTPUT_DIR", R / "data" / "interim" / "fusion")
FUSION_CACHE = _env("FUSION_CACHE_DIR", R / "data" / "cache" / "fusion")
CROPPHEN_OUTPUT = R / "outputs" / "crop_phenology"   # png/csv 결과 -> R/"outputs"/"crop_phenology"
CROPPHEN_PLANET_EXTRACT = R / "data" / "interim" / "crop_phenology" / "planet_extract"    # 중간 데이터 -> R/"data"/"interim"/"crop_phenology"/"planet_extract"

# ── 결과물 (outputs) ──────────────────────────────────────────
FARMMAP_OUT = R / "outputs" / "farmmap"                             # results_*/, figures/, pptx, 필지별_결과*.csv -> R/"outputs"/"farmmap"
S2_RESULTS_DIR = _env("S2_OUT_DIR", R / "outputs" / "sentinel2")               # xgb_*/, crop_experiment*/ -> outputs/sentinel2
S2_REPORT_FIGURES = R / "outputs" / "sentinel2" / "report" / "figures"
KMA_OUTPUT = R / "outputs" / "kma"               # gdd_*.csv/parquet, region_groups.csv -> R/"outputs"/"kma"
KMA_GDD_FILE = KMA_OUTPUT / "gdd_daily_cum.parquet"
FEATURE_OUT = R / "outputs" / "feature_analysis"
RICE_OUT = R / "outputs" / "rice"
LLM_RESULTS = R / "outputs" / "llm_phenology"


def exp_results(name: str) -> Path:
    """experiments/<name> 의 output/, figures/, output_*/ 를 담는 폴더.
    위치: R/"outputs"/"experiments"/<name> (src/·data/ 는 experiments/<name>/ 에 제자리)."""
    return R / "outputs" / "experiments" / name
