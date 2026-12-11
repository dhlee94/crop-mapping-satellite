"""4) 센서 bias 통제 평가: Pearson r, Spearman rho, ubRMSE, 정규화 ubRMSE(= ubRMSE / std(GT)), 크기·셀 수 구간별 분해, 산점도.

ubRMSE = sqrt( mean( ((pred - mean(pred)) - (gt - mean(gt)))^2 ) )   (센서 간 평균 편향 제거)
정규화 ubRMSE = ubRMSE / std(GT), std 는 해당 평가 집합(센서·필지 표본)의 GT 표준편차(모집단, ddof=0).
구간별 분해에서는 구간 내 ubRMSE 를 센서 전체 표본의 std(GT) 로 나눠 구간 간 비교가 되게 한다.
PS(S2동일필지): PS 59필지 중 S2 와 같은 10필지만 뽑은 집합 (센서 효과만 비교하기 위함)
산출: output/metrics_*.csv, figures/scatter_ndvi_*.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config as C

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
METHODS = ["mean", "median", "weighted", "weighted_50", "weighted_50_maxcell", "weighted_50_wfb"]
SMALL = 1500.0
COL = {"소규모": "#2a78d6", "그 외": "#eb6834"}


def metrics(pred, gt, std_ref=None):
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    ok = np.isfinite(p) & np.isfinite(g)
    p, g = p[ok], g[ok]
    n = len(p)
    if n < 3:
        return dict(n=n, r=np.nan, rho=np.nan, bias=np.nan, ubrmse=np.nan, nubrmse=np.nan, rmse=np.nan)
    bias = p.mean() - g.mean()
    ub = float(np.sqrt(np.mean(((p - p.mean()) - (g - g.mean())) ** 2)))
    sd = std_ref if std_ref is not None else g.std()
    return dict(n=n, r=float(np.corrcoef(p, g)[0, 1]), rho=float(pd.Series(p).corr(pd.Series(g), method="spearman")),
                bias=float(bias), ubrmse=ub, nubrmse=float(ub / sd), rmse=float(np.sqrt(np.mean((p - g) ** 2))))


def main():
    C.FIG.mkdir(exist_ok=True)
    d = pd.read_csv(C.OUT / "extract_long.csv", encoding="utf-8-sig", dtype={"fid": str})
    s2f = set(d[d.sensor == "S2"].fid)
    d["size"] = np.where(d.area_m2 < SMALL, "소규모", "그 외")
    sets = {"S2": d[d.sensor == "S2"], "PS": d[d.sensor == "PS"], "PS(S2동일필지)": d[(d.sensor == "PS") & d.fid.isin(s2f)]}
    # 센서 전체 표본의 GT 표준편차 (지수별)
    sd_ref = {(k, i): v[(v["index"] == i) & (v.method == "mean")]["gt"].std(ddof=0) for k, v in sets.items() for i in C.INDICES}

    rows = []
    for k, v in sets.items():
        for i in C.INDICES:
            for m in METHODS:
                x = v[(v["index"] == i) & (v.method == m)]
                rows.append(dict(set=k, index=i, method=m, **metrics(x.value, x["gt"], None)))
    M = pd.DataFrame(rows)
    M.to_csv(C.OUT / "metrics_main.csv", index=False, encoding="utf-8-sig")

    # 크기 / 셀 수 구간별 분해 (NDVI 중심, 모든 지수도 저장)
    rows = []
    for k, v in sets.items():
        v = v.copy()
        qs = v[v.method == "mean"].n_touched
        bins = [0, 100, 200, 300, 1e9] if k.startswith("PS") else [0, 25, 40, 1e9]
        labels = ["≤100", "101–200", "201–300", "301+"] if k.startswith("PS") else ["≤25", "26–40", "41+"]
        v["nbin"] = pd.cut(v.n_touched, bins, labels=labels)
        for i in C.INDICES:
            for m in METHODS:
                x = v[(v["index"] == i) & (v.method == m)]
                for gcol in ("size", "nbin"):
                    for gname, gg in x.groupby(gcol, observed=True):
                        rows.append(dict(set=k, index=i, method=m, by=gcol, group=str(gname), **metrics(gg.value, gg["gt"], sd_ref[(k, i)]),
                                         area_med=gg.area_m2.median(), fields=gg.fid.nunique()))
    S = pd.DataFrame(rows)
    S.to_csv(C.OUT / "metrics_by_group.csv", index=False, encoding="utf-8-sig")

    # 방법 간 값 차이 (weighted vs weighted_50, mean vs weighted_50) / std(GT)
    rows = []
    for k, v in sets.items():
        for i in C.INDICES:
            x = v[v["index"] == i].pivot(index="fid", columns="method", values="value")
            meta = v[(v["index"] == i) & (v.method == "mean")].set_index("fid")
            sdg = sd_ref[(k, i)]
            for fid in x.index:
                rows.append(dict(set=k, index=i, fid=fid, area_m2=meta.loc[fid, "area_m2"], size=meta.loc[fid, "size"], n_touched=meta.loc[fid, "n_touched"],
                                 n_50=meta.loc[fid, "n_50"], gt=meta.loc[fid, "gt_mean"],
                                 d_w_w50=(x.loc[fid, "weighted"] - x.loc[fid, "weighted_50"]) / sdg,
                                 d_mean_w50=(x.loc[fid, "mean"] - x.loc[fid, "weighted_50"]) / sdg,
                                 err_mean=x.loc[fid, "mean"] - meta.loc[fid, "gt_mean"], err_w50=x.loc[fid, "weighted_50"] - meta.loc[fid, "gt_mean"],
                                 err_w=x.loc[fid, "weighted"] - meta.loc[fid, "gt_mean"]))
    D = pd.DataFrame(rows)
    D.to_csv(C.OUT / "method_diff.csv", index=False, encoding="utf-8-sig")

    # weighted_50 추출 성공률 (n_50>0) 과 유효 면적 비율
    ok = d[(d["index"] == "ndvi") & (d.method == "mean")].copy()
    ok["w50_ok"] = ok.n_50 > 0
    ok.groupby(["sensor", "size"]).agg(fields=("fid", "nunique"), w50_success=("w50_ok", "mean"), n_touched_med=("n_touched", "median"),
                                       n_50_med=("n_50", "median"), area_valid_frac=("area_valid_frac", "mean")).to_csv(C.OUT / "success_rate.csv", encoding="utf-8-sig")

    # 산점도 (NDVI, 방법 4종 x 센서)
    show = ["mean", "median", "weighted", "weighted_50"]
    for sens, cols in (("S2", "S2"), ("PS", "PS")):
        v = sets[cols]
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.9))
        for ax, m in zip(axes, show):
            x = v[(v["index"] == "ndvi") & (v.method == m)].dropna(subset=["value"])
            for sz, c in COL.items():
                y = x[x["size"] == sz]
                ax.scatter(y["gt"], y.value, s=45, color=c, edgecolor="#fcfcfb", linewidth=1.2, label=f"{sz} (n={len(y)})", zorder=3)
            lo = min(x["gt"].min(), x.value.min()) - 0.03
            hi = max(x["gt"].max(), x.value.max()) + 0.03
            ax.plot([lo, hi], [lo, hi], ls="--", color="#898881", lw=1, label="1:1", zorder=1)
            if len(x) >= 3:
                a, b = np.polyfit(x["gt"], x.value, 1)
                ax.plot([lo, hi], [a * lo + b, a * hi + b], color="#0b0b0b", lw=1.6, label="회귀선", zorder=2)
            mt = metrics(x.value, x["gt"])
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_title(f"{sens} · {m}", loc="left", fontsize=11)
            ax.text(0.04, 0.96, f"r={mt['r']:.3f}  ρ={mt['rho']:.3f}\nubRMSE={mt['ubrmse']:.3f} (정규화 {mt['nubrmse']:.2f})\nbias={mt['bias']:+.3f}  n={mt['n']}",
                    transform=ax.transAxes, va="top", fontsize=9, bbox=dict(boxstyle="round", fc="#fcfcfb", ec="#d9d8d3"))
            ax.set_xlabel("SkySat 0.5m GT (NDVI)" + (" · 중앙값" if m == "median" else ""))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="#e5e4df", lw=0.8)
        axes[0].set_ylabel(f"{sens} NDVI")
        axes[0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.suptitle(f"SkySat GT vs 실제 {sens} NDVI — 추출 기법별 (면적 1,500 m² 미만 = 소규모)", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(C.FIG / f"scatter_ndvi_{sens}.png", dpi=130)
        plt.close(fig)

    pd.set_option("display.width", 230, "display.max_columns", 30)
    n = M[(M["index"] == "ndvi")].set_index(["set", "method"])[["n", "r", "rho", "bias", "ubrmse", "nubrmse"]].round(3)
    print(n)
    print(pd.read_csv(C.OUT / "success_rate.csv", encoding="utf-8-sig").round(3))


if __name__ == "__main__":
    main()
