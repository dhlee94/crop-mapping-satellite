"""31개 지역을 GDD/기온 특성으로 묶는다 (Ward 계층 군집). 입력: outputs/kma/gdd_by_region.csv + data/raw/kma.

특성(지역 대표 관측소의 2025·2026 평균, 4~10월 기준)
  gdd_season  4~10월 GDD(10°C)      gdd_spring 4~5월 GDD      gdd_summer 7~8월 GDD     gdd_autumn 9~10월 GDD
  dtr         일교차(Tmax-Tmin) 평균   frost_last  봄 마지막 서리(Tmin<0) 일(연중 일수)   frost_first 가을 첫 서리 일
고도·위도·경도는 군집에 넣지 않고, 묶인 뒤 해석에만 쓴다.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import gdd_by_region as g

ROOT = Path(__file__).resolve().parent
FEATS = ["gdd_season", "gdd_spring", "gdd_summer", "gdd_autumn", "dtr", "frost_last", "frost_first"]


def features() -> pd.DataFrame:
    res = pd.read_csv(PATHS.KMA_OUTPUT / "gdd_by_region.csv")
    res["stn"] = res.station.str.extract(r"\((\d+)\)")[0]
    st = pd.read_parquet(PATHS.KMA_RAW_DIR / "stations_aws.parquet")
    st = st.assign(stn=st.STN_ID.str.strip(), lon=st.LON.astype(float), lat=st.LAT.astype(float))[["stn", "lon", "lat"]]
    t = g.load_temps()
    t["tavg"] = (t.ta_max + t.ta_min) / 2
    t["gdd"] = (t.tavg - 10).clip(lower=0)
    t["dtr"] = t.ta_max - t.ta_min
    rows = []
    for _, r in res.iterrows():
        x = t[t.stn == r.stn].set_index("date").sort_index()
        f = dict(region=r.region)
        per = []
        for y in (2025, 2026):
            s = x[x.index.year == y]
            m = lambda a, b: s[(s.index >= f"{y}-{a}") & (s.index <= f"{y}-{b}")]
            fr = s[s.ta_min < 0]
            per.append(dict(
                gdd_season=m("04-01", "10-31").gdd.sum(), gdd_spring=m("04-01", "05-31").gdd.sum(),
                gdd_summer=m("07-01", "08-31").gdd.sum(), gdd_autumn=m("09-01", "10-31").gdd.sum(),
                dtr=m("04-01", "10-31").dtr.mean(),
                frost_last=fr[fr.index <= f"{y}-06-30"].index.dayofyear.max(),     # 봄 마지막 서리
                frost_first=fr[fr.index >= f"{y}-07-01"].index.dayofyear.min()))   # 가을 첫 서리
        f.update(pd.DataFrame(per).mean().to_dict())
        rows.append(f)
    df = pd.DataFrame(rows).merge(res[["region", "crops", "station", "ht_m", "stn"]], on="region").merge(st, on="stn")
    return df


def main():
    df = features()
    X = StandardScaler().fit_transform(df[FEATS])
    print("k  silhouette")
    sil = {k: silhouette_score(X, AgglomerativeClustering(k, linkage="ward").fit_predict(X)) for k in range(2, 9)}
    for k, v in sil.items():
        print(f"{k}  {v:.3f}")
    k = 5
    df["cluster"] = AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    order = df.groupby("cluster").gdd_season.mean().sort_values(ascending=False).index
    df["group"] = df.cluster.map({c: i + 1 for i, c in enumerate(order)})
    df = df.sort_values(["group", "gdd_season"], ascending=[True, False]).drop(columns=["cluster"])
    df.round(1).to_csv(PATHS.KMA_OUTPUT / "region_groups.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 30)
    print(df[["group", "region", "crops", "gdd_season", "gdd_spring", "gdd_summer", "gdd_autumn", "dtr", "frost_last", "frost_first", "ht_m", "lat"]].round(1).to_string(index=False))
    print(df.groupby("group")[FEATS + ["ht_m", "lat", "lon"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
