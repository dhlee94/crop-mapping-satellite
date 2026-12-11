"""PlanetScope + Sentinel-2 를 한 obs 로 합치기 (같은 필지 id: "<도>_<시군>:<id>").

    obs = build_fusion_obs(fields, crop_of, ps_indices=["ndvi", "ndre"], s2_indices=["ndvi", "ndre"], s2_bands=["B11"])
    # {"ps_ndvi": df, "ps_ndre": df, "s2_ndvi": df, ..., "s2_B11": df}   각 df = [field_id, date, value]

- 두 센서 모두 보정 없는 원시 값. 열 이름 접두어(ps_, s2_)로 구분한다.
- 시간 맞춤:  daily=False (기본) -> 관측이 있는 날짜의 합집합만, 센서에 관측이 없는 날은 빈 칸 (값을 만들어내지 않음)
              daily=True       -> 매일 1행. 센서별로 관측 사이를 선형 보간하되 max_gap_days 보다 긴 공백은 빈 칸으로 둠.
- 기간은 두 센서가 겹치는 2025-10-01 ~ 2026-10-30 로 자른다.
"""
from __future__ import annotations

import pandas as pd

from cropphen.loader import default_csv, load_csv
from .s2 import load_s2_obs

START, END = pd.Timestamp("2025-10-01"), pd.Timestamp("2026-10-30")


def interpolate_daily(df: pd.DataFrame, start=START, end=END, max_gap_days: int = 15) -> pd.DataFrame:
    """[field_id, date, value] -> 필지별 일 단위. 관측 사이 선형 보간, 인접 관측이 max_gap_days 보다 멀면 NaN."""
    days = pd.date_range(start, end, freq="D")
    out = []
    for fid, g in df.groupby("field_id"):
        g = g.sort_values("date").drop_duplicates("date")
        s = pd.Series(g["value"].to_numpy(), index=g["date"])
        d = s.reindex(s.index.union(days)).interpolate("time", limit_area="inside").reindex(days)
        # 가장 가까운 앞/뒤 관측까지의 거리로 긴 공백 제거
        idx = pd.Series(s.index, index=s.index)
        prev = idx.reindex(days, method="ffill"); nxt = idx.reindex(days, method="bfill")
        gap = (nxt - prev).dt.days
        d[(gap > max_gap_days) & ~d.index.isin(s.index)] = float("nan")
        out.append(pd.DataFrame({"field_id": fid, "date": days, "value": d.to_numpy()}).dropna())
    return pd.concat(out, ignore_index=True) if out else df.iloc[0:0]


def build_fusion_obs(fields: dict[str, str], ps_indices=("ndvi", "ndre", "msavi"), s2_indices=("ndvi", "ndre", "msavi"),
                     s2_bands=(), daily: bool = False, max_gap_days: int = 15) -> dict[str, pd.DataFrame]:
    """fields = {field_id: 데이터 작물 폴더 이름(PS csv 위치)}. 작물 라벨 자체는 모델 입력에 들어가지 않는다."""
    ids = list(fields)
    obs = {}
    for idx in ps_indices:
        parts = []
        for crop in sorted(set(fields.values())):
            d = load_csv(default_csv(crop), idx)
            parts.append(d[d["field_id"].isin([f for f in ids if fields[f] == crop])])
        obs[f"ps_{idx}"] = pd.concat(parts, ignore_index=True)
    s2 = load_s2_obs(s2_indices, s2_bands, fields=ids)
    obs.update({f"s2_{k}": v for k, v in s2.items()})
    for k, v in obs.items():
        v = v[(v["date"] >= START) & (v["date"] <= END)]
        obs[k] = interpolate_daily(v, max_gap_days=max_gap_days) if daily and k.startswith("s2_") else v
    return obs
