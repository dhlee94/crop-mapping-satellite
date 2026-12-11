"""작물별 필지-픽셀 매칭 전략 비교 실험 (작물당 필지 N개, 기본 10).

입력 : data/interim/sentinel2/{pixelmatch,pixelmatch_iqm,pixelmatch_median}/pixelmatch_s2.parquet
출력 : outputs/sentinel2/crop_experiment_all/  (CSV 3개 + PNG 3장)

비교 기준
  - 기준 전략은 area (면적가중). 기존 GEE 통계와 일치함을 확인한 전략이라 기준으로 쓴다.
  - 공통 유효 집합: 해당 지수가 10개 전략 모두에서 계산된 (필지, 장면)만 사용 -> 전략 간 같은 관측으로 비교.
  - nMAE = |전략 - area| 평균 / area 값의 표준편차 (지수 간 단위 차이 제거)
  - roughness (NDVI) = 시계열 2차 차분 |x[t] - (x[t-1]+x[t+1])/2| 의 중앙값 (작을수록 매끈 = 노이즈 작음)
  - retention = area 로 유효했던 (필지, 장면) 중 해당 전략도 NDVI 가 계산된 비율

실행: python experiments/sentinel2/scripts/crop_strategy_experiment.py [--n 10] [--seed 42]
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRCS = [PATHS.S2_PIXELMATCH_DIR / d / "pixelmatch_s2.parquet" for d in ("pixelmatch", "pixelmatch_iqm", "pixelmatch_median")]
OUT = PATHS.S2_RESULTS_DIR / "crop_experiment_all"
CROPS = ["벼", "콩", "배추", "마늘", "양파"]
STRATS = ["full", "center", "area", "pcs1", "pcs3", "iqm_center", "iqm_full",
          "median_center", "median_full", "wmedian_area"]
LABEL = {"full": "Full-pixels", "center": "Pixel-center", "area": "Area-weighted (기준)",
         "pcs1": "PCS 1×1", "pcs3": "PCS 3×3", "iqm_center": "IQM center", "iqm_full": "IQM full",
         "median_center": "Median center", "median_full": "Median full", "wmedian_area": "Weighted median"}
# 검증된 범주형 팔레트 슬롯 1~5 (validate_palette.js 통과; 대비 WARN -> 범례 + 값 표시 CSV 로 보완)
COLOR = {"full": "#2a78d6", "center": "#eb6834", "area": "#1baf7a", "pcs1": "#eda100", "pcs3": "#e87ba4",
         "iqm_center": "#6250d6", "iqm_full": "#008300", "median_center": "#e34948", "median_full": "#0b0b0b",
         "wmedian_area": "#898781"}
INDICES = ["NDVI", "EVI", "NDRE", "MCARI", "LSWI", "PSRI", "EBI", "BSI", "NDSVI", "NDRI"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
MIN_OBS = 15   # 표본 필지 자격: area 기준 valid_frac>=0.8 인 관측 수


def style():
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    })


def load(n: int, seed: int):
    df = pd.concat([pd.read_parquet(f) for f in SRCS], ignore_index=True)
    for c in ["strategy", "crop", "field_id"]:
        df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    area = df[df.strategy == "area"]
    ok = area[(area.valid_frac >= 0.8) & area.NDVI.notna()].groupby("field_id").size()
    npix = area.groupby("field_id").n_pix.max()
    rng = np.random.default_rng(seed)
    rows = []
    for crop in CROPS:
        fids = sorted(f for f in area.loc[area.crop == crop, "field_id"].unique() if ok.get(f, 0) >= MIN_OBS)
        pick = rng.choice(fids, size=min(n, len(fids)), replace=False)
        rows += [dict(crop=crop, field_id=f, area_px=int(npix[f]), n_obs_ok=int(ok[f]),
                      eligible_in_crop=len(fids)) for f in pick]
    sample = pd.DataFrame(rows)
    return df[df.field_id.isin(sample.field_id)].copy(), sample


def wide(sub: pd.DataFrame, col: str) -> pd.DataFrame:
    w = sub.pivot_table(index=["crop", "field_id", "item_id", "date"], columns="strategy", values=col, observed=True, dropna=False)
    return w.reindex(columns=STRATS)


def roughness(series: pd.DataFrame) -> float:
    """series: 날짜순 한 필지의 값. 2차 차분 절댓값 중앙값."""
    x = series.sort_index().to_numpy(dtype=float)
    return np.nan if len(x) < 3 else float(np.nanmedian(np.abs(x[1:-1] - (x[:-2] + x[2:]) / 2)))


def metrics(d: pd.DataFrame):
    rows_idx, rows_sum = [], []
    for crop in CROPS:
        sub = d[d.crop == crop]
        wnd = wide(sub, "NDVI")
        valid_area = wnd["area"].notna() & (wide(sub, "valid_frac")["area"] > 0)
        for idx in INDICES:
            w = wide(sub, idx).dropna()          # 공통 유효 집합
            if len(w) < 5:
                continue
            sd = w["area"].std()
            for s in STRATS:
                diff = w[s] - w["area"]
                rows_idx.append(dict(crop=crop, index=idx, strategy=s, n=len(w),
                                     bias=diff.mean(), MAE=diff.abs().mean(),
                                     nMAE=diff.abs().mean() / sd if sd > 0 else np.nan,
                                     corr=w[s].corr(w["area"])))
        common = wnd.dropna()
        for s in STRATS:
            rough = [roughness(g.set_index("date")[s]) for _, g in common.reset_index().groupby("field_id")]
            rows_sum.append(dict(crop=crop, strategy=s, n_common=len(common),
                                 roughness_NDVI=np.nanmedian(rough),
                                 retention=wnd.loc[valid_area, s].notna().mean()))
    return pd.DataFrame(rows_idx), pd.DataFrame(rows_sum)


# ---------------------------------------------------------------- 그림
def fig_timeseries(d, sample, path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for ax, crop in zip(axes.ravel(), CROPS):
        s = sample[sample.crop == crop].sort_values("area_px")
        fid = s.iloc[len(s) // 2].field_id            # 면적 중앙값 필지
        sub = d[(d.field_id == fid) & (d.valid_frac >= 0.8)]
        for st in STRATS:
            g = sub[sub.strategy == st].dropna(subset=["NDVI"]).sort_values("date")
            ax.plot(g.date, g.NDVI, color=COLOR[st], lw=2.4 if st == "area" else 1.2,
                    marker="o", ms=2.5, label=LABEL[st], alpha=0.95, zorder=3 if st == "area" else 2)
        ax.set_title(f"{crop}  ·  {fid}  ({int(s.iloc[len(s) // 2].area_px)}픽셀)", loc="left", color=INK, fontsize=12)
        ax.set_ylabel("NDVI")
        ax.tick_params(axis="x", labelrotation=30)
    leg = axes.ravel()[-1]
    leg.axis("off")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    leg.legend(h, l, loc="center", frameon=False, fontsize=13)
    fig.suptitle("작물별 대표 필지(표본 10개 중 면적 중앙값) NDVI 시계열 - 매칭·집계 전략 10종", x=0.01, ha="left",
                 fontsize=15, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_summary(summ, idx, path):
    fig, axes = plt.subplots(1, 3, figsize=(26, 5.6), constrained_layout=True)
    nd = idx[idx["index"] == "NDVI"]
    specs = [
        (axes[0], nd, "nMAE", "NDVI 차이 (vs area)\nnMAE = MAE / area 표준편차  (작을수록 area 와 비슷)", [x for x in STRATS if x != "area"]),
        (axes[1], summ, "roughness_NDVI", "NDVI 시계열 거칠기\n2차 차분 중앙값  (작을수록 매끈)", STRATS),
        (axes[2], summ, "retention", "유효 관측 유지율\narea 로 유효했던 관측 중 값이 나온 비율", STRATS),
    ]
    for ax, tab, col, title, strats in specs:
        k = len(strats)
        wbar = 0.8 / k
        for j, st in enumerate(strats):
            v = [tab[(tab.crop == c) & (tab.strategy == st)][col].mean() for c in CROPS]
            x = np.arange(len(CROPS)) + (j - (k - 1) / 2) * wbar
            ax.bar(x, v, width=wbar - 0.04, color=COLOR[st], label=LABEL[st], zorder=3)
            for xi, vi in zip(x, v):
                if np.isfinite(vi):
                    ax.text(xi, vi, f"{vi:.0%}" if col == "retention" else f"{vi:.3f}" if vi < 1 else f"{vi:.2f}",
                            ha="center", va="bottom", fontsize=7.5, color=INK2, rotation=90)
        ax.set_xticks(np.arange(len(CROPS)), CROPS)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.12)
        if col == "retention":
            ax.set_ylim(0, 1.15)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.14), fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_heatmap(idx, path):
    fig, axes = plt.subplots(1, 5, figsize=(26, 5.8), constrained_layout=True)
    sts = [x for x in STRATS if x != "area"]
    vmax = idx[idx.strategy.isin(sts)]["nMAE"].quantile(0.98)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#2a78d6", "#0d366b"])
    for ax, crop in zip(axes, CROPS):
        t = idx[(idx.crop == crop) & idx.strategy.isin(sts)].pivot(index="index", columns="strategy", values="nMAE")
        t = t.reindex(index=INDICES, columns=sts)
        im = ax.imshow(t.to_numpy(), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(sts)), [LABEL[s].split(" (")[0] for s in sts], rotation=35, ha="right")
        ax.set_yticks(range(len(INDICES)), INDICES if crop == CROPS[0] else [])
        ax.set_title(crop, loc="left", color=INK)
        ax.grid(False)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="#ffffff" if v > vmax * 0.55 else INK)
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="nMAE (vs area)")
    fig.suptitle("지수별 area 대비 차이 (nMAE, 작물별)", x=0.01, ha="left", fontsize=15, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="작물당 필지 수")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    d, sample = load(a.n, a.seed)
    sample.to_csv(OUT / "sample_fields.csv", index=False, encoding="utf-8-sig")
    idx, summ = metrics(d)
    idx.to_csv(OUT / "metrics_by_index.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(OUT / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    fig_timeseries(d, sample, OUT / "fig1_ndvi_timeseries.png")
    fig_summary(summ, idx, OUT / "fig2_summary.png")
    fig_heatmap(idx, OUT / "fig3_index_heatmap.png")
    pd.set_option("display.width", 200)
    print(sample.groupby("crop", sort=False).agg(fields=("field_id", "size"), area_px_median=("area_px", "median"),
                                                  eligible=("eligible_in_crop", "first")))
    print(summ.pivot(index="crop", columns="strategy", values="roughness_NDVI").reindex(CROPS)[STRATS].round(4))
    print(summ.pivot(index="crop", columns="strategy", values="retention").reindex(CROPS)[STRATS].round(3))
    print(idx[idx["index"] == "NDVI"].pivot(index="crop", columns="strategy", values="nMAE").reindex(CROPS)[STRATS].round(3))
    print(summ.groupby("strategy")[["roughness_NDVI", "retention"]].mean().reindex(STRATS).round(4))
    print(idx[idx["index"] == "NDVI"].groupby("strategy").nMAE.mean().reindex(STRATS).round(3))
    print("outputs:", OUT)


if __name__ == "__main__":
    main()
