"""Sentinel-2 필지 통계(data/interim/sentinel2/data_stats/all_stats_{10,20,60}m.csv) -> cropphen 과 같은 obs 형식.

    obs = load_s2_obs(indices=["ndvi", "ndre", "msavi"], bands=["B11"], crops=["콩"])
    # {"ndvi": DataFrame[field_id, date, value], ..., "B11": ...}

- field_id 는 PlanetScope 쪽과 같은 "<도>_<시군>:<id>" 로 만든다 (region 의 공백 -> '_'), 그래서 지역 파싱을 그대로 쓴다.
- 값은 필지 내 평균 반사율(0~1). 센서가 달라 PlanetScope 처럼 NDVI 범위로 보정하지 않고 원시값을 쓴다.
- 구름 등으로 유효 픽셀이 부족한 장면(valid_frac < min_valid)은 제외. year_season 컬럼은 작물을 암시하므로 쓰지 않는다.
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

DATA_DIR = PATHS.S2_DATA_STATS

# 12개 밴드와 그것이 들어 있는 파일
BANDS_BY_FILE = {
    "10m": ["B02", "B03", "B04", "B08"],
    "20m": ["B05", "B06", "B07", "B8A", "B11", "B12"],
    "60m": ["B01", "B09"],
}
ALL_BANDS = [b for v in BANDS_BY_FILE.values() for b in v]

# 지수 정의 (일반적인 정의). 필요한 밴드와 계산식.
INDEX_DEFS = {
    "ndvi":  (("B08", "B04"),        lambda b: (b["B08"] - b["B04"]) / (b["B08"] + b["B04"])),
    "ndre":  (("B8A", "B05"),        lambda b: (b["B8A"] - b["B05"]) / (b["B8A"] + b["B05"])),
    "gndvi": (("B08", "B03"),        lambda b: (b["B08"] - b["B03"]) / (b["B08"] + b["B03"])),
    "savi":  (("B08", "B04"),        lambda b: 1.5 * (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + 0.5)),
    "osavi": (("B08", "B04"),        lambda b: (b["B08"] - b["B04"]) / (b["B08"] + b["B04"] + 0.16)),
    "msavi": (("B08", "B04"),        lambda b: (2 * b["B08"] + 1 - np.sqrt((2 * b["B08"] + 1) ** 2 - 8 * (b["B08"] - b["B04"]))) / 2),
    "ndmi":  (("B08", "B11"),        lambda b: (b["B08"] - b["B11"]) / (b["B08"] + b["B11"])),   # 수분(SWIR)
    "nbr":   (("B08", "B12"),        lambda b: (b["B08"] - b["B12"]) / (b["B08"] + b["B12"])),   # SWIR2
    # --- 추가 지수 (ndmi 는 LSWI 와 같은 식: (NIR-SWIR1)/(NIR+SWIR1))
    "nirv":  (("B08", "B04"),        lambda b: (b["B08"] - b["B04"]) / (b["B08"] + b["B04"]) * b["B08"]),   # 수관 NIR 반사 (NDVI x NIR)
    "evi2":  (("B08", "B04"),        lambda b: 2.5 * (b["B08"] - b["B04"]) / (b["B08"] + 2.4 * b["B04"] + 1)),
    "mndwi": (("B03", "B11"),        lambda b: (b["B03"] - b["B11"]) / (b["B03"] + b["B11"])),   # 개방 수면(담수)
    "psri":  (("B02", "B04", "B06"), lambda b: (b["B04"] - b["B02"]) / b["B06"]),   # 노화·황변(카로티노이드/엽록소)
    "cire":  (("B8A", "B05"),        lambda b: b["B8A"] / b["B05"] - 1),   # 레드엣지 엽록소 지수
    "ndti":  (("B11", "B12"),        lambda b: (b["B11"] - b["B12"]) / (b["B11"] + b["B12"])),   # 작물 잔사
    "bsi":   (("B02", "B04", "B08", "B11"),
              lambda b: ((b["B11"] + b["B04"]) - (b["B08"] + b["B02"])) / ((b["B11"] + b["B04"]) + (b["B08"] + b["B02"]))),   # 나지 토양
}


def _need_bands(indices, bands) -> set[str]:
    need = set(bands)
    for i in indices:
        if i not in INDEX_DEFS:
            raise ValueError(f"알 수 없는 지수 {i!r}. 가능: {list(INDEX_DEFS)}")
        need |= set(INDEX_DEFS[i][0])
    bad = need - set(ALL_BANDS)
    if bad:
        raise ValueError(f"알 수 없는 밴드 {sorted(bad)}. 가능: {ALL_BANDS}")
    return need


def load_s2_obs(indices=("ndvi", "ndre", "msavi"), bands=(), crops=None, fields=None,
                data_dir: str | Path = DATA_DIR, min_valid: float = 0.9) -> dict[str, pd.DataFrame]:
    """-> {이름: DataFrame[field_id, date, value]}  (cropphen.load_obs 반환과 같은 형태, 단계 대신 지수/밴드 이름)."""
    data_dir = Path(data_dir)
    need = _need_bands(indices, bands)
    merged = None
    for res, names in BANDS_BY_FILE.items():
        want = [b for b in names if b in need]
        if not want and res != "10m":
            continue
        first = res == "10m"
        cols = ["scene_id", "field_id"] + (["date", "region", "crop", "valid_frac"] if first else []) + want
        df = pd.read_csv(data_dir / f"all_stats_{res}.csv", encoding="utf-8-sig", usecols=cols)
        if first:
            df = df[df["valid_frac"] >= min_valid]
            if crops:
                df = df[df["crop"].isin(list(crops))]
            df["fid"] = df["region"].str.replace(" ", "_") + ":" + df["field_id"]
            merged = df.drop(columns=["region", "valid_frac"])
        else:
            merged = merged.merge(df, on=["scene_id", "field_id"], how="left")
    if fields is not None:
        merged = merged[merged["fid"].isin(list(fields))]
    merged["date"] = pd.to_datetime(merged["date"])

    obs = {}
    for name in list(indices) + list(bands):
        v = INDEX_DEFS[name][1](merged) if name in INDEX_DEFS else merged[name]
        d = pd.DataFrame({"field_id": merged["fid"], "date": merged["date"], "value": v}).replace([np.inf, -np.inf], np.nan).dropna()
        obs[name] = d.groupby(["field_id", "date"], as_index=False)["value"].mean()
    return obs


def field_crops(data_dir: str | Path = DATA_DIR) -> pd.Series:
    """field_id("<도>_<시군>:<id>") -> 작물 라벨 (평가의 정답용. 모델 입력에는 쓰지 않는다)."""
    df = pd.read_csv(Path(data_dir) / "all_stats_10m.csv", encoding="utf-8-sig", usecols=["field_id", "region", "crop"])
    df["fid"] = df["region"].str.replace(" ", "_") + ":" + df["field_id"]
    return df.drop_duplicates("fid").set_index("fid")["crop"]
