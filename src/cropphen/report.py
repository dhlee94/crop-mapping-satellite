"""그래프: 필지별 곡선 격자, 지역별 요약(곡선 + 날짜 분포), 지역 비교. matplotlib 만 사용한다."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .loader import to_daily
from .phenology import PRESETS, CropConfig, role_indices, smooth_and_derivatives

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "grid.color": "#e6e6e6", "grid.linewidth": .6})

COL = {"SOS": "#009E73", "Peak": "#D55E00", "EOS": "#0072B2"}   # Okabe-Ito (색각이상 안전)
GRAY, DARK = "#c4c4c4", "#444"


# ------------------------------------------------------------------ 필지별 곡선 격자
def plot_field_grid(detail: dict, roles: dict, ncols: int = 2):
    """run_fields() 의 detail -> 필지별 곡선 격자 figure. (회색=보간 원자료, 파랑/빨강=평활, 점선=SOS/Peak/EOS)"""
    n = len(detail)
    nrows = max((n + ncols - 1) // ncols, 1)
    fig = plt.figure(figsize=(14, 3.2 * nrows))
    for k, (fid, d) in enumerate(detail.items(), 1):
        ax = fig.add_subplot(nrows, ncols, k)
        ax.plot(d["sos_daily"], c="lightgray", lw=1)
        ax.set_title(f"{fid} (obs {d['n_obs']})", fontsize=9)
        r = d["result"]
        if r is None:
            continue
        ax.plot(r.sos_smooth, c="C0", label=roles["sos"].upper())
        if roles["peak"] != roles["sos"]:
            ax.plot(r.peak_smooth, c="C3", lw=1, alpha=.8, label=roles["peak"].upper())
        for i, c in [(r.sos, "g"), (r.peak, "r"), (r.eos, "b")]:
            ax.axvline(i, c=c, ls="--", lw=1)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 지역별 요약
def _month_ticks(year: int):
    jan1 = pd.Timestamp(f"{year}-01-01")
    return [(pd.Timestamp(f"{year}-{m:02d}-01") - jan1).days for m in range(4, 12)]


def _doy(res: pd.DataFrame, year: int) -> pd.DataFrame:
    res = res.copy()
    for c in ["SOS", "Peak", "EOS"]:
        res[c + "_d"] = (pd.to_datetime(res[c], errors="coerce") - pd.Timestamp(f"{year}-01-01")).dt.days
    return res


def plot_regions(res: pd.DataFrame, obs: dict, out_dir: str | Path, year: int = 2026,
                 crop: CropConfig | str = "soybean", source: str = "ps") -> list[Path]:
    """지역마다 PNG 한 장 + 전체 지역 비교 1장 (_전체_지역_비교.png). 만든 파일 경로 목록을 반환.

    res : run_fields() 결과 (또는 저장한 CSV 를 읽은 DataFrame; field, region, SOS, Peak, EOS, season_days 필요)
    obs : load_obs() 결과 (곡선을 다시 그리는 데 쓴다)
    패널: (왼) SOS 지수 곡선 + 각 필지 SOS  (가운데) Peak 지수 곡선 + 각 필지 Peak·EOS  (오른) 날짜 분포
    """
    cfg = PRESETS[crop] if isinstance(crop, str) else crop
    roles = role_indices(source)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = _doy(res, year)
    months = _month_ticks(year)
    paths = []

    def smooth(role, fid):
        return smooth_and_derivatives(to_daily(obs[role], fid, year)[0], cfg)[0]

    def month_axis(ax):
        ax.set_xticks(months)
        ax.set_xticklabels([f"{m}월" for m in range(4, 12)], fontsize=8)
        ax.set_xlim(months[0] - 5, months[-1] + 25)

    curves = {r["field"]: (smooth("sos", r["field"]), smooth("peak", r["field"]))
              for _, r in res[res["Peak"].notna()].iterrows()}

    for reg in res.groupby("region").size().sort_values(ascending=False).index:
        g = res[res["region"] == reg]
        ok = g[g["Peak"].notna()]
        if ok.empty:
            continue
        fail = len(g) - len(ok)
        fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.9]})
        panels = [(f"{roles['sos'].upper()} 곡선 · SOS", ["SOS"]), (f"{roles['peak'].upper()} 곡선 · Peak, EOS", ["Peak", "EOS"])]
        for k, (name, cols) in enumerate(panels):
            ax = axs[k]
            for _, r in ok.iterrows():
                y = curves[r["field"]][k]
                ax.plot(y, c=GRAY, lw=.8, alpha=.7, zorder=1)
                for c in cols:
                    ax.scatter(r[c + "_d"], y[int(r[c + "_d"])], s=14, c=COL[c], zorder=3,
                               edgecolor="white", linewidth=.5)
            ax.plot(np.median([curves[f][k] for f in ok["field"]], axis=0), c=DARK, lw=2, zorder=2)
            for c in cols:
                ax.axvline(ok[c + "_d"].median(), c=COL[c], lw=1, ls="--", zorder=0)
            month_axis(ax)
            ax.grid(axis="y")
            ax.set_ylim(0.1, 1.0)
            ax.set_title(name, fontsize=11, loc="left")
            if k == 0:
                ax.set_ylabel("지수 (NDVI 범위로 보정)", fontsize=9)
        ax = axs[2]  # 날짜 분포: 필지별 점 + 중앙값/사분위
        for j, c in enumerate(["SOS", "Peak", "EOS"]):
            d = ok[c + "_d"].to_numpy()
            ax.scatter(d, j + (np.random.default_rng(j).random(len(d)) - .5) * .45, s=9, c=COL[c], alpha=.45, linewidth=0)
            q1, md, q3 = np.percentile(d, [25, 50, 75])
            ax.plot([q1, q3], [j, j], c=DARK, lw=4, solid_capstyle="round", zorder=3)
            ax.scatter(md, j, s=36, c="white", edgecolor=DARK, zorder=4)
            ax.text(q3 + 3, j + .27, (pd.Timestamp(f"{year}-01-01") + pd.Timedelta(days=int(md))).strftime("%m/%d"),
                    fontsize=9, color=DARK)
        ax.set_yticks(range(3))
        ax.set_yticklabels(["SOS", "Peak", "EOS"])
        ax.invert_yaxis()
        month_axis(ax)
        ax.grid(axis="x")
        ax.set_title("날짜 분포 (굵은 선=사분위, 흰 점=중앙값)", fontsize=11, loc="left")
        fig.suptitle(f"{reg}  ·  필지 {len(g)}개 (성공 {len(ok)}{f', 실패 {fail}' if fail else ''})  ·  "
                     f"시즌 중앙값 {ok['season_days'].median():.0f}일", x=0.01, ha="left", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, .94))
        p = out_dir / f"{reg}.png"
        fig.savefig(p, dpi=115)
        plt.close(fig)
        paths.append(p)
    paths.append(_plot_region_comparison(res[res["Peak"].notna()], out_dir / "_전체_지역_비교.png", months))
    return paths


def _plot_region_comparison(ok: pd.DataFrame, path: Path, months: list[int]) -> Path:
    """지역별 SOS/Peak/EOS 중앙값(점)과 사분위(선). SOS 빠른 지역부터."""
    order = ok.groupby("region")["SOS_d"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(12, 0.52 * len(order) + 1.6))
    for y, reg in enumerate(order):
        g = ok[ok["region"] == reg]
        for c, dy in zip(["SOS", "Peak", "EOS"], [-.22, 0, .22]):
            q1, md, q3 = np.percentile(g[c + "_d"], [25, 50, 75])
            ax.plot([q1, q3], [y + dy] * 2, c=COL[c], lw=3, solid_capstyle="round", alpha=.55)
            ax.scatter(md, y + dy, s=30, c=COL[c], edgecolor="white", linewidth=.6, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{r} ({(ok['region'] == r).sum()})" for r in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xticks(months)
    ax.set_xticklabels([f"{m}월" for m in range(4, 12)])
    ax.grid(axis="x")
    ax.set_xlim(months[0] - 5, months[-1] + 25)
    for c, color in COL.items():
        ax.scatter([], [], c=color, label=c)
    ax.legend(loc="upper right", frameon=False, ncol=3, bbox_to_anchor=(1, 1.07))
    ax.set_title("지역별 SOS · Peak · EOS (점=중앙값, 선=사분위, 괄호=필지 수; SOS 빠른 순)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
