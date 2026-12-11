"""6) 센서 간 기울기(gain)·편향 보정 지표 + 필지 간 값의 폭(spread) 비교.

slope  : 회귀 pred = a*gt + b 의 a (1이면 센서 폭이 GT와 같음)
cal_rmse_loo : pred 를 GT 로 선형 보정(gt ≈ c*pred + d)한 뒤 남는 RMSE, 보정계수는 해당 필지를 뺀 나머지로 추정(leave-one-out)
              → 10필지에서 보정계수를 같은 표본으로 맞추면 과대평가되므로 LOO 사용.
cal_nrmse    : cal_rmse_loo / std(GT)
spread       : 필지 간 값의 표준편차·범위 (필지당 값 1개 → 필지들 사이의 퍼짐)
산출: output/metrics_calibrated.csv, output/spread_ndvi.csv, figures/spread_ndvi_fields.png, figures/spread_ndvi_bars.png"""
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
METHODS = ["mean", "median", "weighted", "weighted_50"]


def loo_cal_rmse(p, g):
    n = len(p)
    res = []
    for i in range(n):
        m = np.arange(n) != i
        c, d = np.polyfit(p[m], g[m], 1)
        res.append(g[i] - (c * p[i] + d))
    return float(np.sqrt(np.mean(np.square(res))))


def main():
    d = pd.read_csv(C.OUT / "extract_long.csv", encoding="utf-8-sig", dtype={"fid": str})
    s2f = set(d[d.sensor == "S2"].fid)
    sets = {"S2": d[d.sensor == "S2"], "PS": d[d.sensor == "PS"], "PS(S2동일필지)": d[(d.sensor == "PS") & d.fid.isin(s2f)]}
    rows = []
    for k, v in sets.items():
        for i in C.INDICES:
            for m in METHODS:
                x = v[(v["index"] == i) & (v.method == m)].dropna(subset=["value"])
                p, g = x.value.to_numpy(float), x["gt"].to_numpy(float)
                a, b = np.polyfit(g, p, 1)
                ub = float(np.sqrt(np.mean(((p - p.mean()) - (g - g.mean())) ** 2)))
                cal = loo_cal_rmse(p, g)
                rows.append(dict(set=k, index=i, method=m, n=len(p), r=np.corrcoef(p, g)[0, 1], slope=a, sd_pred=p.std(ddof=0), sd_gt=g.std(ddof=0),
                                 ubrmse=ub, nubrmse=ub / g.std(ddof=0), cal_rmse_loo=cal, cal_nrmse=cal / g.std(ddof=0)))
    M = pd.DataFrame(rows)
    M.to_csv(C.OUT / "metrics_calibrated.csv", index=False, encoding="utf-8-sig")

    # ---- 폭(NDVI): SkySat GT / S2 / PS , 같은 10필지 기준 + PS 59필지
    sp = []
    s2set = sets["S2"][(sets["S2"]["index"] == "ndvi") & (sets["S2"].method == "mean")]
    gt10 = s2set.set_index("fid")["gt_mean"]
    def row(name, s, n):
        sp.append(dict(series=name, n=n, min=s.min(), max=s.max(), range=s.max() - s.min(), sd=s.std(ddof=0), mean=s.mean()))
    row("SkySat GT (10필지)", gt10, 10)
    for m in METHODS:
        x = sets["S2"][(sets["S2"]["index"] == "ndvi") & (sets["S2"].method == m)].set_index("fid").value
        row(f"S2 {m} (10필지)", x, 10)
    for m in METHODS:
        x = sets["PS(S2동일필지)"][(sets["PS(S2동일필지)"]["index"] == "ndvi") & (sets["PS(S2동일필지)"].method == m)].set_index("fid").value
        row(f"PS {m} (같은 10필지)", x, 10)
    ps59 = sets["PS"][(sets["PS"]["index"] == "ndvi") & (sets["PS"].method == "mean")].set_index("fid")
    row("SkySat GT (PS 59필지)", ps59.gt_mean, 59)
    for m in METHODS:
        x = sets["PS"][(sets["PS"]["index"] == "ndvi") & (sets["PS"].method == m)].set_index("fid").value
        row(f"PS {m} (59필지)", x, 59)
    SP = pd.DataFrame(sp)
    SP.to_csv(C.OUT / "spread_ndvi.csv", index=False, encoding="utf-8-sig")

    # ---- 그림 1: 필지 10개를 GT 순으로 세운 값
    order = gt10.sort_values().index
    fig, ax = plt.subplots(figsize=(11, 5.2))
    xs = np.arange(len(order))
    ax.plot(xs, gt10[order], "-o", color="#0b0b0b", lw=2, ms=7, label="SkySat GT", zorder=5)
    series = [("S2 mean", sets["S2"], "mean", "#eb6834", "s"), ("S2 weighted", sets["S2"], "weighted", "#2a78d6", "D"),
              ("PS mean (같은 10필지)", sets["PS(S2동일필지)"], "mean", "#1baf7a", "^")]
    for lab, S, m, c, mk in series:
        y = S[(S["index"] == "ndvi") & (S.method == m)].set_index("fid").value[order]
        ax.plot(xs, y, "-" + mk, color=c, lw=1.5, ms=6, label=lab, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([f[-6:] for f in order], rotation=0, fontsize=9)
    ax.set_xlabel("필지 (SkySat GT NDVI 낮은 순, 끝 6자리 ID)")
    ax.set_ylabel("필지 대표 NDVI (필지당 1개)")
    ax.set_title("필지 10개의 NDVI — 센서·기법별로 필지 간 값이 얼마나 퍼지는가", loc="left")
    ax.grid(color="#e5e4df")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIG / "spread_ndvi_fields.png", dpi=130)
    plt.close(fig)

    # ---- 그림 2: 폭(SD) 막대
    S10 = SP[SP.series.str.contains("10필지")].copy()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    cols = ["#0b0b0b"] + ["#eb6834"] * 4 + ["#1baf7a"] * 4
    b = ax.barh(S10.series[::-1], S10.sd[::-1], color=cols[::-1])
    for r, s in zip(b, S10.sd[::-1]):
        ax.text(s + 0.003, r.get_y() + r.get_height() / 2, f"{s:.3f}", va="center", fontsize=9)
    ax.set_xlabel("필지 간 표준편차 (NDVI) — 클수록 필지 간 차이를 크게 봄")
    ax.set_title("같은 10필지에서 필지 간 값의 폭 (SkySat GT 대비)", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e5e4df")
    fig.tight_layout()
    fig.savefig(C.FIG / "spread_ndvi_bars.png", dpi=130)
    plt.close(fig)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    q = M[(M["index"] == "ndvi")].set_index(["set", "method"])[["n", "r", "slope", "sd_pred", "sd_gt", "nubrmse", "cal_nrmse"]].round(3)
    print(q)
    print()
    print(SP.round(3).to_string(index=False))
    print()
    a = M[M.method.isin(["mean", "weighted"])].pivot_table(index=["set", "index"], columns="method", values=["slope", "nubrmse", "cal_nrmse"]).round(2)
    print(a)


if __name__ == "__main__":
    main()
