"""모델 입력(필지 x [밴드_구간]) 시각화: 작물별 밴드 시계열 + NDVI 필지별 곡선.
실행: python plot_inputs.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from s2fields.classification import features as base, plotting
plotting.setup(None)

COLORS = plotting.CROP_COLORS
BANDS = base.BANDS["10m"] + base.BANDS["20m"]


def to_long(X, meta):
    """wide(B02_0422 ...) -> long(field, crop, band, date, value)"""
    d = X.copy()
    d["field_id"], d["crop"] = meta["field_id"].values, meta["crop"].values
    d = d.melt(["field_id", "crop"], var_name="k", value_name="v")
    d[["band", "md"]] = d["k"].str.rsplit("_", n=1, expand=True)
    d["date"] = pd.to_datetime("2026" + d["md"], format="%Y%m%d")
    return d.drop(columns=["k", "md"])


def main():
    df = base.load_all()
    X, meta = base.build_features(df)
    L = to_long(X, meta)
    n = meta.crop.value_counts()
    # 요약 수치 출력
    mm = L.groupby(["band","crop","date"]).v.mean().reset_index()
    for b in ("ndvi","B11"):
        for crop in COLORS:
            x = mm[(mm.band==b)&(mm.crop==crop)]
            print(b, crop, "max", x.loc[x.v.idxmax(),"date"].strftime("%m-%d"), round(x.v.max(),2), "min", x.loc[x.v.idxmin(),"date"].strftime("%m-%d"), round(x.v.min(),2), "4월", round(x.v.iloc[0],2))

    # 1) 밴드별 작물 평균 +- 1 std
    fig, axes = plt.subplots(3, 4, figsize=(17, 10), sharex=True)
    for ax, b in zip(axes.ravel(), BANDS):
        for crop, c in COLORS.items():
            g = L[(L.band == b) & (L.crop == crop)].groupby("date").v.agg(["mean", "std"])
            ax.plot(g.index, g["mean"], color=c, lw=2, label=f"{crop} (n={n[crop]})")
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.15)
        ax.set_title(b); ax.grid(alpha=.3)
    for ax in axes.ravel()[len(BANDS):]:
        ax.axis("off")
    axes[0, 0].legend()
    fig.suptitle("작물별 밴드 시계열 (15일 구간, 필지 평균 ± 1σ)")
    fig.autofmt_xdate(); fig.tight_layout()
    plotting.save(fig, "input_band_timeseries.png", dpi=130); plt.close(fig)

    # 슬라이드용: 핵심 4개 밴드만 크게 (평균선 + 25~75% 범위)
    key = [("ndvi", "NDVI (식생 활력)"), ("B04", "B04 Red (엽록소 흡수)"), ("B8A", "B8A NIR (잎 구조)"), ("B11", "B11 SWIR (수분)")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax, (b, title) in zip(axes.ravel(), key):
        for crop, c in COLORS.items():
            g = L[(L.band == b) & (L.crop == crop)].groupby("date").v
            ax.plot(g.mean().index, g.mean(), color=c, lw=2.6, label=f"{crop} ({n[crop]:,})")
            ax.fill_between(g.mean().index, g.quantile(.25), g.quantile(.75), color=c, alpha=.12)
        ax.set_title(title, loc="left"); ax.grid(alpha=.3); plotting.clean_axes(ax)
    axes[0, 0].legend(ncol=2, frameon=False, fontsize=11)
    fig.suptitle("작물별 생육 패턴: 15일 구간별 필지 평균 (음영 = 25~75% 범위)", x=0.02, ha="left", fontsize=15)
    fig.autofmt_xdate(); fig.tight_layout()
    plotting.save(fig, "slide3_crop_timeseries.png"); plt.close(fig)

    # 2) NDVI: 필지별 곡선(연한 선) + 작물 평균(굵은 선)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5), sharey=True)
    for ax, (crop, c) in zip(axes, COLORS.items()):
        g = L[(L.band == "ndvi") & (L.crop == crop)]
        for _, f in g.groupby("field_id"):
            ax.plot(f.date, f.v, color=c, alpha=.15, lw=.8)
        m = g.groupby("date").v.mean()
        ax.plot(m.index, m, color="k", lw=2)
        ax.set_title(f"{crop} NDVI (필지 {n[crop]}개)"); ax.grid(alpha=.3)
    fig.autofmt_xdate(); fig.tight_layout()
    plotting.save(fig, "input_ndvi_per_field.png", dpi=130); plt.close(fig)

    # 3) 원시 관측(보간 전) 개수: 구간별 실제 관측이 있는 필지 비율 -> 보간 의존도
    edges = plotting.bin_edges()
    df["bin"] = pd.cut(df.date, edges, labels=edges[:-1] + pd.Timedelta(days=base.STEP / 2))
    cov = (df.dropna(subset=["bin"]).groupby(["crop", "bin"], observed=True).field_id.nunique()
             .unstack(0).div(n, axis=1).fillna(0))
    fig, ax = plt.subplots(figsize=(9, 4))
    for crop, c in COLORS.items():
        ax.plot(pd.to_datetime(cov.index), cov[crop], "o-", color=c, label=crop)
    ax.set_ylim(0, 1.05); ax.set_ylabel("실제 관측이 있는 필지 비율"); ax.grid(alpha=.3); ax.legend()
    ax.set_title("구간별 실제 관측 비율 (낮으면 보간값 비중이 큼)")
    fig.autofmt_xdate(); fig.tight_layout()
    plotting.save(fig, "input_observation_coverage.png", dpi=130)


if __name__ == "__main__":
    main()
