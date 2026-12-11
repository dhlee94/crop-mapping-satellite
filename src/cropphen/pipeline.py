"""필지 일괄 실행: 관측 불러오기 -> 필지별 SOS/Peak/EOS 추출 -> 결과 표(+ quality 점수)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .loader import default_csv, fields_in_folder, load_csv, scale_to_ndvi, season_max_gap, to_daily
from .phenology import NoPeakError, PhenologyError, extract_phenology, role_indices

MIN_GROUP = 3  # 지역 내 필지가 이보다 적으면 sigma 계산이 무의미해 quality 를 비워 둔다


def load_obs(source: str = "ps", *, csv: str | Path | None = None, data_crop: str = "콩",
             region: str | None = None, fields_from: str | Path | None = None,
             n: int = 0) -> dict[str, pd.DataFrame]:
    """단계(sos/peak/eos) -> NDVI 범위로 보정한 관측 DataFrame[field_id, date, value]. 같은 지수는 한 번만 읽는다.

    csv 모드(기본): csv(없으면 data/interim/fusion/regions_<data_crop>/timeseries_long.csv) 에서 읽는다.
    fields_from  : <지역>_<작물>.geojson 폴더. 이 폴더의 필지만 남긴다 (csv 모드).
    """
    roles = role_indices(source)
    csv = csv or default_csv(data_crop)
    cache = {}
    for idx in set(roles.values()):
        raw = load_csv(csv, idx, region=region)
        cache[idx] = scale_to_ndvi(raw, idx)
    if fields_from:
        keep = fields_in_folder(fields_from)
        cache = {i: o[o["field_id"].isin(keep)] for i, o in cache.items()}
    return {role: cache[idx] for role, idx in roles.items()}


def add_quality(df: pd.DataFrame) -> pd.DataFrame:
    """지역별로 season_days 가 지역 평균에서 몇 sigma 벗어났는지로 quality 점수 부여.
    |z|<=1:100, <=2:75, <=3:50, 그 밖:0.  추출 실패 필지·표본 부족 지역은 빈 값."""
    if "season_days" not in df:
        return df
    df.insert(1, "region", df["field"].str.split(":").str[0])
    g = df.groupby("region")["season_days"]
    std = g.transform(lambda x: x.std(ddof=0))
    z = ((df["season_days"] - g.transform("mean")) / std).abs()
    q = pd.Series(0.0, index=df.index)
    q[z <= 3], q[z <= 2], q[z <= 1] = 50, 75, 100
    q[(g.transform("count") < MIN_GROUP) | (std == 0)] = float("nan")
    df["quality"] = q.where(df["season_days"].notna())
    return df


def run_fields(obs: dict[str, pd.DataFrame], year: int = 2026, crop: str = "soybean",
               n: int = 0) -> tuple[pd.DataFrame, dict]:
    """필지별 SOS/Peak/EOS 추출.

    n: 해당 연도 관측이 많은 순으로 N개 필지만 (0 = 전체).
    반환: (결과 DataFrame, {field_id: {"n_obs", "sos_daily", "result"(실패면 None)}})
      결과 컬럼: field, region, n_obs, max_gap, SOS, Peak, EOS, peak_value, season_days, quality
      실패한 필지는 SOS 컬럼에 사유가 들어간다: '부적합: …'(곡선 최댓값이 임계값 미만), '실패: …'.
    """
    sos_obs = obs["sos"]
    counts = (sos_obs[sos_obs["date"].dt.year == year].groupby("field_id").size()
              .sort_values(ascending=False))
    fids = (counts.head(n) if n > 0 else counts).index
    rows, detail = [], {}
    for fid in fids:
        try:
            sos_s, info = to_daily(obs["sos"], fid, year)
            peak_s, _ = to_daily(obs["peak"], fid, year)
            eos_s, _ = to_daily(obs["eos"], fid, year)
        except ValueError as e:  # 관측 부족
            rows.append(dict(field=fid, n_obs=0, SOS=f"실패: {e}"))
            continue
        base = dict(field=fid, n_obs=info["n_obs"])
        detail[fid] = dict(n_obs=info["n_obs"], sos_daily=sos_s, result=None)
        try:
            r = extract_phenology(sos_s, year, crop, peak_series=peak_s, eos_series=eos_s)
        except NoPeakError as e:
            rows.append(dict(base, SOS=f"부적합: {e}"))
            continue
        except PhenologyError as e:
            rows.append(dict(base, SOS=f"실패: {e}"))
            continue
        detail[fid]["result"] = r
        rows.append(dict(base, max_gap=season_max_gap(obs["sos"], fid, r.sos_date, r.eos_date),
                         SOS=r.sos_date, Peak=r.peak_date, EOS=r.eos_date,
                         peak_value=round(float(r.peak_smooth[r.peak]), 2),
                         season_days=r.eos - r.sos))
    return add_quality(pd.DataFrame(rows)), detail
