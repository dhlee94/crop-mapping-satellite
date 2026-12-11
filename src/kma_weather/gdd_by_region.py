"""지역(시군)별 GDD 비교. 수집된 원본(data/raw/kma)을 읽어 '후처리'하는 별도 단계 (수집기와 분리).

방법
  - 지역 = 필지 geojson 파일명의 '시도_시군' (작물은 합침). 위치 = 그 지역 필지 중심점들의 평균.
  - 지역마다 가장 가까운 AWS 관측소(ASOS 포함, 일통계 ta_max/ta_min)를 고른다.
    조건: 분석 기간 일수의 95% 이상에서 최고·최저기온이 모두 있을 것.
  - 일 GDD = max((Tmax + Tmin)/2 - Tbase, 0)  (상한 컷오프 없음). Tbase = 10°C, 5°C 두 가지.
  - 결측일은 0 으로 채우지 않고 누적에서 제외하되, 지역별 결측일 수를 함께 보고한다.
출력: outputs/kma/gdd_by_region.csv, outputs/kma/gdd_daily_cum.parquet
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parent
GEOJSON = PATHS.FIELDS_DIR
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-09")
MIN_COVER = 0.95
BASES = (10, 5)


def region_centroids() -> pd.DataFrame:
    rows = []
    for f in sorted(GEOJSON.glob("*.geojson")):
        sido, sigun, crop = f.stem.split("_")
        d = json.load(open(f, encoding="utf-8"))
        pts = np.array([[c.x, c.y] for c in (shape(ft["geometry"]).centroid for ft in d["features"])])
        rows.append(dict(region=f"{sido} {sigun}", crop=crop, n=len(pts), lon=pts[:, 0].sum(), lat=pts[:, 1].sum()))
    df = pd.DataFrame(rows)
    g = df.groupby("region").agg(n=("n", "sum"), lon=("lon", "sum"), lat=("lat", "sum"), crops=("crop", lambda s: "/".join(sorted(set(s)))))
    g["lon"], g["lat"] = g["lon"] / g["n"], g["lat"] / g["n"]
    return g.reset_index()


def haversine(lon1, lat1, lon2, lat2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def load_temps() -> pd.DataFrame:
    w = pd.concat(pd.read_parquet(f) for f in glob.glob(str(PATHS.KMA_RAW_DIR / "aws/daily/year=*/data.parquet")))
    w = w[w.obs.isin(["ta_max", "ta_min"])].copy()
    w["v"] = pd.to_numeric(w["val"], errors="coerce")
    w["date"] = pd.to_datetime(w["tm"], format="%Y%m%d")
    t = w.pivot_table(index=["stn", "date"], columns="obs", values="v", aggfunc="first").reset_index()
    return t[(t.date >= START) & (t.date <= END)]


def main():
    out = PATHS.KMA_OUTPUT
    out.mkdir(exist_ok=True)
    reg = region_centroids()
    st = pd.read_parquet(PATHS.KMA_RAW_DIR / "stations_aws.parquet")
    st = st.assign(stn=st["STN_ID"].str.strip(), lon=st["LON"].astype(float), lat=st["LAT"].astype(float), ht=st["HT"].astype(float),
                   name=st["STN_KO"])[["stn", "lon", "lat", "ht", "name"]]
    t = load_temps()
    ndays = (END - START).days + 1
    ok = t.dropna(subset=["ta_max", "ta_min"]).groupby("stn").size() / ndays
    good = st[st.stn.isin(ok[ok >= MIN_COVER].index)].reset_index(drop=True)
    print(f"기간 {START.date()}~{END.date()} {ndays}일 | 관측소 {len(st)} 중 커버리지 {MIN_COVER:.0%}+ : {len(good)}")

    days = pd.date_range(START, END)
    daily, rows = {}, []
    for _, r in reg.iterrows():
        d = haversine(r.lon, r.lat, good.lon.values, good.lat.values)
        k = int(np.argmin(d))
        s = good.iloc[k]
        x = t[t.stn == s.stn].set_index("date").reindex(days)
        tavg = (x.ta_max + x.ta_min) / 2
        rec = dict(region=r.region, crops=r.crops, parcels=int(r.n), station=f"{s['name']}({s.stn})", dist_km=round(float(d[k]), 1),
                   ht_m=s.ht, missing_days=int(tavg.isna().sum()))
        for b in BASES:
            g = (tavg - b).clip(lower=0)
            daily[(r.region, b)] = g
            for y in (2025, 2026):
                yr = g[g.index.year == y]
                rec[f"gdd{b}_{y}_year"] = round(float(yr.sum(skipna=True)), 1)
                sea = g[(g.index >= f"{y}-04-01") & (g.index <= f"{y}-10-31")]
                rec[f"gdd{b}_{y}_apr_oct"] = round(float(sea.sum(skipna=True)), 1)
        rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(out / "gdd_by_region.csv", index=False, encoding="utf-8-sig")
    cum = pd.DataFrame({f"{k[0]}|{k[1]}": v.fillna(0).groupby(v.index.year).cumsum() for k, v in daily.items()})
    cum.to_parquet(out / "gdd_daily_cum.parquet")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(res.sort_values("gdd10_2026_apr_oct", ascending=False)[
        ["region", "crops", "station", "dist_km", "ht_m", "missing_days", "gdd10_2025_apr_oct", "gdd10_2026_apr_oct", "gdd5_2026_apr_oct"]].to_string(index=False))


if __name__ == "__main__":
    main()
