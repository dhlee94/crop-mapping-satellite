"""콩 vs 벼를 가르는 변수 찾기 (LLM 호출 없음, 비용 없음).

  half_month_auc(region)                 지수 8 + 밴드 12 의 반월 단위 AUC (+ 평균 곡선 그림)
  consistent_cues(regions)               6월 물대기 신호(SWIR, 5~6월)를 뺀 7~10월 변수와 곡선 모양 지표 중
                                         여러 지역에서 같은 방향으로 분리되는 것

AUC: 0.5 = 구분 못함, 1.0 = 콩이 항상 더 큼, 0.0 = 콩이 항상 더 작음. 지역 내 콩 필지 수가 작으면 불안정하다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.s2 import ALL_BANDS, INDEX_DEFS, field_crops, load_s2_obs

SWIR = {"B11", "B12", "ndmi", "nbr", "B09", "B01", "mndwi", "ndti", "bsi"}   # SWIR/담수 계열 (consistent_cues 에서는 제외)
NEW_INDICES = ["nirv", "evi2", "mndwi", "psri", "cire", "ndti", "bsi"]


def auc(x, y) -> float:
    """Mann-Whitney AUC (x 가 y 보다 클 확률). 표본이 3개 미만이면 NaN."""
    if len(x) < 3 or len(y) < 3:
        return np.nan
    r = pd.Series(np.concatenate([x, y])).rank().values
    return (r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y))


def _half_month(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("M").astype(str) + np.where(dates.dt.day <= 15, "a", "b")


def _load(region: str, variables, crops=("콩", "벼")):
    """-> (field_id -> 작물 라벨, {변수: DataFrame[field_id, date, value]})"""
    lab = field_crops()
    ids = lab[lab.isin(list(crops)) & lab.index.str.startswith(region + ":")]
    obs = load_s2_obs([v for v in variables if v in INDEX_DEFS], [v for v in variables if v in ALL_BANDS],
                      crops=list(crops), fields=list(ids.index))
    return ids, obs


def half_month_auc(region: str, start: str = "2026-05-15", end: str = "2026-10-31", plot_out: str | None = None) -> pd.DataFrame:
    """지역의 콩 vs 벼: 변수(지수 8 + 밴드 12) x 반월 단위 AUC 표. plot_out 이 있으면 평균 ± 표준편차 곡선 그림 저장."""
    variables = list(INDEX_DEFS) + ALL_BANDS
    ids, obs = _load(region, variables)
    print(f"{region}: 콩 {(ids == '콩').sum()}  벼 {(ids == '벼').sum()}")
    long = pd.concat([d.assign(var=k) for k, d in obs.items()])
    long["crop"] = long.field_id.map(ids)
    long = long[(long.date >= start) & (long.date <= end)]
    long["bin"] = _half_month(long.date)
    fb = long.groupby(["var", "bin", "field_id", "crop"]).value.median().reset_index()
    table = fb.groupby(["var", "bin"]).apply(
        lambda g: auc(g[g.crop == "콩"].value.values, g[g.crop == "벼"].value.values), include_groups=False).unstack("bin")
    if plot_out:
        _plot_mean_curves(fb, variables, f"{region} 콩 vs 벼: 반월 단위 필지 중앙값의 평균 ± 표준편차", plot_out)
    return table


def top_separating(table: pd.DataFrame, n: int = 12) -> pd.Series:
    """AUC 표에서 0.5 에서 가장 먼 (변수, 시기) 상위 n개의 AUC."""
    s = (table - 0.5).abs().stack().sort_values(ascending=False).head(n)
    return pd.Series({k: table.loc[k] for k in s.index})


def _plot_mean_curves(fb, variables, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(4, 5, figsize=(17, 11), sharex=True)
    for ax, v in zip(axes.ravel(), variables):
        g = fb[fb["var"] == v]
        for crop, col in (("콩", "#1f77b4"), ("벼", "#d95f02")):
            m = g[g.crop == crop].groupby("bin").value.agg(["mean", "std"])
            ax.plot(m.index, m["mean"], color=col, lw=1.8, label=crop)
            ax.fill_between(m.index, m["mean"] - m["std"], m["mean"] + m["std"], color=col, alpha=0.18, lw=0)
        ax.set_title(v, fontsize=10, loc="left")
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=100)
    print("saved", out)


def shape_feats(s: pd.Series) -> dict | None:
    """날짜 index 의 시계열 -> 곡선 모양 지표 (일 단위 선형보간 후). 관측이 8개 미만이면 None."""
    s = s[~s.index.duplicated()].sort_index()
    if len(s) < 8:
        return None
    d = s.resample("D").mean().interpolate()
    pk, v = d.idxmax(), d.max()
    pre, post = d[:pk], d[pk:]
    rise_days = (pk - pre.idxmin()).days or 1
    fall_days = (d.index[-1] - pk).days or 1
    return dict(peak_doy=pk.day_of_year, peak_val=v,
                width70=(d >= 0.7 * v).sum(), width85=(d >= 0.85 * v).sum(),
                rise_slope=(v - pre.min()) / rise_days, fall_slope=(v - post.iloc[-1]) / fall_days,
                rise_over_fall=rise_days / fall_days, end_ratio=post.iloc[-1] / v,
                aug_mean=d["2026-08-01":"2026-08-31"].mean(), oct_mean=d["2026-10-01":].mean())


def consistent_cues(regions, start_bins: str = "2026-07-01", end: str = "2026-10-31",
                    shape_vars=("ndvi", "ndre", "B08", "B05"), exclude=SWIR):
    """여러 지역에서 같은 방향(AUC > 0.5 또는 모두 < 0.5)으로 분리되는 단서.
    -> (반월 변수 표, 곡선 모양 표). 열 = 지역별 AUC + 최소분리(지역 중 가장 약한 분리도), 최소분리 순."""
    variables = [v for v in list(INDEX_DEFS) + ALL_BANDS if v not in exclude]
    res_bin, res_shape = {}, {}
    for reg in regions:
        ids, obs = _load(reg, variables)
        long = pd.concat([d.assign(var=k) for k, d in obs.items()])
        long["crop"] = long.field_id.map(ids)
        long = long[(long.date >= start_bins) & (long.date <= end)]
        long["bin"] = _half_month(long.date)
        fb = long.groupby(["var", "bin", "field_id", "crop"]).value.median().reset_index()
        for (v, b), g in fb.groupby(["var", "bin"]):
            res_bin.setdefault((v, b), {})[reg] = auc(g[g.crop == "콩"].value.values, g[g.crop == "벼"].value.values)
        for name in shape_vars:
            full = obs[name][(obs[name].date >= "2026-05-15") & (obs[name].date <= end)]
            feats = {fid: f for fid, g in full.groupby("field_id") if (f := shape_feats(g.set_index("date").value))}
            F = pd.DataFrame(feats).T
            F["crop"] = ids.reindex(F.index)
            for c in [c for c in F.columns if c != "crop"]:
                res_shape.setdefault((name, c), {})[reg] = auc(F.loc[F.crop == "콩", c].astype(float).values,
                                                               F.loc[F.crop == "벼", c].astype(float).values)

    def tidy(res):
        T = pd.DataFrame(res).T[list(regions)]
        same = (T > 0.5).all(axis=1) | (T < 0.5).all(axis=1)
        T["최소분리"] = (T[list(regions)] - 0.5).abs().min(axis=1) + 0.5
        return T[same].sort_values("최소분리", ascending=False)

    return tidy(res_bin), tidy(res_shape)
