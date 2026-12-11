"""cropphen: 위성 식생지수 시계열 -> 작물 생육 단계(SOS / Peak / EOS) 추출 라이브러리.

    from cropphen import load_obs, run_fields
    obs = load_obs("ps", fields_from="data/raw/cleaned_soy_geojson")   # SOS=MSAVI, Peak/EOS=NDRE (NDVI 범위로 보정)
    df, detail = run_fields(obs, year=2026, crop="soybean")   # 필지별 SOS/Peak/EOS 표

단일 필지만 직접 쓸 때는 extract_phenology(sos_series, year, crop, peak_series=..., eos_series=...).
"""
from .loader import load_csv, scale_to_ndvi, season_max_gap, to_daily
from .phenology import (PRESETS, CropConfig, NoPeakError, PhenologyError, PhenologyResult, extract_phenology,
                        role_indices)
from .pipeline import add_quality, load_obs, run_fields

__all__ = [
    "CropConfig", "PRESETS", "PhenologyResult", "PhenologyError", "NoPeakError",
    "extract_phenology", "role_indices",
    "load_csv", "scale_to_ndvi", "to_daily", "season_max_gap",
    "load_obs", "run_fields", "add_quality",
]
__version__ = "0.1.0"
