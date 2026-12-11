"""필지 시계열 불러오기(csv), 일 단위 보간, 지수 값 범위 보정.

  csv  : 시계열 CSV(field_id, acquired, value, [clear, region, crop]) 읽기

(field_id, date, value) 관측치를 주고, to_daily() 가 1/1~12/31 일 단위 선형 보간 배열로 바꿔
extract_phenology() 의 입력 형태(전제 조건)를 맞춘다.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import os
from pathlib import Path

import numpy as np
import pandas as pd


def fusion_output_root() -> Path:
    """시계열 CSV(regions_<작물>/timeseries_long.csv)가 있는 폴더. FUSION_OUTPUT_DIR 환경변수가 우선."""
    return Path(os.environ.get("FUSION_OUTPUT_DIR", PATHS.FUSION_OUTPUT))


# ------------------------------------------------------------------ 지수 값 범위 보정
# phenology 임계값(peak_threshold, min_ndvi, rise_reach)은 NDVI 범위 기준이다. 다른 지수는 p2~p98 이
# NDVI 의 p2~p98 과 같아지도록 선형 변환해 같은 임계값을 쓴다 (콩 2026 전체 필지 기준으로 측정한 값).
NDVI_RANGE = (0.145, 0.882)
INDEX_RANGE = {"ndvi": (0.145, 0.882), "ndre": (0.100, 0.693), "msavi": (-0.039, 0.498)}


def scale_to_ndvi(obs: pd.DataFrame, index: str) -> pd.DataFrame:
    """obs(value 컬럼) 를 NDVI 범위로 선형 보정한 복사본. 범위를 모르는 지수(gndvi 등)는 이 데이터의 p2~p98."""
    lo, hi = INDEX_RANGE.get(index) or tuple(np.percentile(obs["value"], [2, 98]))
    out = obs.copy()
    out["value"] = NDVI_RANGE[0] + (out["value"] - lo) * (NDVI_RANGE[1] - NDVI_RANGE[0]) / (hi - lo)
    return out


# ------------------------------------------------------------------ 필지 목록
def fields_in_folder(folder) -> set:
    """<지역>_<작물>.geojson 들에서 '<지역>:<field_id>' (timeseries_long.csv 의 field_id 형식) 집합."""
    import geopandas as gpd
    keep = set()
    for f in sorted(Path(folder).glob("*.geojson")):
        region = f.stem.rsplit("_", 1)[0]
        keep |= {f"{region}:{x}" for x in gpd.read_file(f)["field_id"]}
    return keep


# ------------------------------------------------------------------ csv
def default_csv(data_crop: str = "콩") -> Path:
    return fusion_output_root() / f"regions_{data_crop}" / "timeseries_long.csv"


def load_csv(path: str | Path, index: str = "ndvi", crop: str | None = None,
             region: str | None = None, min_clear: float = 0.9) -> pd.DataFrame:
    """timeseries_long.csv -> DataFrame[field_id, date, value] (같은 날 여러 capture는 평균)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df["index"] == index]
    if crop and "crop" in df:
        df = df[df["crop"] == crop]
    if region and "region" in df:
        df = df[df["region"] == region]
    if "clear" in df:  # 실측은 UDM2 구름 없는 비율로 거른다 (clear 정보 없는 행은 fusion이므로 유지)
        df = df[df["clear"].isna() | (df["clear"] >= min_clear)]
    df["date"] = pd.to_datetime(df["acquired"], format="ISO8601").dt.normalize()
    return df.groupby(["field_id", "date"], as_index=False)["value"].mean()


# ------------------------------------------------------------------ 일 단위 보간
def to_daily(obs: pd.DataFrame, field_id: str, year: int,
             pad_days: int = 60) -> tuple[np.ndarray, dict]:
    """한 필지의 관측치를 year-01-01 ~ 12-31 일 단위 선형 보간 배열로 변환.

    관측이 없는 양 끝(연초/연말)은 첫/마지막 관측값으로 채운다(np.interp 기본 동작).
    반환: (daily[365 or 366], info{n_obs, first, last, max_gap_days})
    """
    g = obs[obs["field_id"] == field_id].sort_values("date")
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    g = g[(g["date"] >= days[0] - pd.Timedelta(days=pad_days)) &
          (g["date"] <= days[-1] + pd.Timedelta(days=pad_days))]  # 경계 보간용 여유분
    if len(g) < 3:
        raise ValueError(f"{field_id}: {year}년 관측치 부족 ({len(g)}개)")
    x = (g["date"] - days[0]).dt.days.to_numpy()
    y = g["value"].to_numpy(dtype=float)
    daily = np.interp(np.arange(len(days)), x, y)
    inyear = g[(g["date"] >= days[0]) & (g["date"] <= days[-1])]
    gaps = np.diff(x)
    info = dict(n_obs=len(inyear), first=g["date"].min().date(), last=g["date"].max().date(),
                max_gap_days=int(gaps.max()) if len(gaps) else 0)
    return daily, info


def season_max_gap(obs: pd.DataFrame, field_id: str, start, end) -> int:
    """start~end(포함) 구간 안에서 연속 관측 사이 가장 긴 간격(일).

    구간 경계(start, end)도 끝점으로 취급하므로, 구간 가장자리의 관측 공백도 반영된다.
    """
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    d = obs.loc[(obs["field_id"] == field_id) & (obs["date"] >= s) & (obs["date"] <= e), "date"]
    pts = pd.Series(sorted({s, e, *d})).diff().dropna()
    return int(pts.dt.days.max()) if len(pts) else 0
