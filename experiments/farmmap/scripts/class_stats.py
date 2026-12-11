"""논/밭 라벨별 필지 간 특징 분포: 평균·σ, 3σ 범위/이탈 비율, 사분위, 논-밭 간격(Cohen's d). 2025 vs 2026.

"논이라고 라벨된 필지들의 특징이 서로 비슷한가 / 밭도 그런가"를 본다 (필지 안 픽셀 통계가 아니라 필지 간 분포).
입력: IN/feature_matrix_<region>_<year>.csv, IN/per_field_wide.csv   (기본 results_matched: 관측 수를 맞춘 특징)
출력: OUT/class_stats.csv        지역·연도·클래스(논/밭/전체)·특징별 분포 통계
      OUT/class_separation.csv   특징별 Cohen's d (논-밭), 연도별
      OUT/class_outliers.csv     3σ 이탈 필지 비율과 그 필지의 정답률/라벨변경 여부
      OUT/class_ndvi_curves.png  월별 NDVI: 중앙값, IQR 띠, 평균±3σ 띠
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

rcParams["font.family"] = "Noto Sans KR"
rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
COL = {"논": "#1baf7a", "밭": "#eb6834"}
REGIONS = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}
MONTHS = [5, 6, 7, 8, 9, 10]


def describe(v):
    v = v[~np.isnan(v)]
    mu, sd = v.mean(), v.std(ddof=1)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(n=len(v), mean=mu, std=sd, min=v.min(), q1=q1, median=med, q3=q3, max=v.max(), iqr=q3 - q1,
                cv=sd / abs(mu) if mu else np.nan, lo_3sigma=mu - 3 * sd, hi_3sigma=mu + 3 * sd,
                frac_outside_3sigma=float(((v < mu - 3 * sd) | (v > mu + 3 * sd)).mean()),
                frac_outside_tukey=float(((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(PATHS.FARMMAP_OUT / "results_matched"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    inp = Path(a.inp)
    out = Path(a.out) if a.out else inp
    meta = pd.read_csv(inp / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")

    stats, sep, outl = [], [], []
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), facecolor=SURF, sharey=True)
    for r, (reg, reg_kr) in enumerate(REGIONS.items()):
        m = meta[meta["region"] == reg_kr].sort_values("field_id").reset_index(drop=True)
        for c, year in enumerate((2025, 2026)):
            X = pd.read_csv(inp / f"feature_matrix_{reg}_{year}.csv", dtype={"field_id": str}, encoding="utf-8-sig")
            X = X.set_index("field_id").loc[m["field_id"]].drop(columns=["n_obs"])
            y = m[f"label_{year}"].to_numpy()
            ncor = m[f"n_correct_{year}_mean"].to_numpy()
            for f in X.columns:
                v = X[f].to_numpy(float)
                for cls, mask in (("논", y == "논"), ("밭", y == "밭"), ("전체", np.ones(len(y), bool))):
                    stats.append(dict(region=reg_kr, year=year, cls=cls, feature=f, **describe(v[mask])))
                a_, b_ = v[y == "논"], v[y == "밭"]
                sp = np.sqrt(((len(a_) - 1) * a_.var(ddof=1) + (len(b_) - 1) * b_.var(ddof=1)) / (len(a_) + len(b_) - 2))
                sep.append(dict(region=reg_kr, year=year, feature=f, cohens_d=abs(a_.mean() - b_.mean()) / sp,
                                iqr_overlap=max(0.0, min(np.percentile(a_, 75), np.percentile(b_, 75)) -
                                                max(np.percentile(a_, 25), np.percentile(b_, 25))) /
                                (max(np.percentile(a_, 75), np.percentile(b_, 75)) -
                                 min(np.percentile(a_, 25), np.percentile(b_, 25)))))
            # 클래스별 3σ 이탈 필지: 월별 NDVI 6개 중 하나라도 자기 클래스 평균±3σ 밖
            nd = [f"ndvi_m{mm}" for mm in MONTHS]
            for cls in ("논", "밭"):
                mask = y == cls
                Z = (X.loc[mask, nd] - X.loc[mask, nd].mean()) / X.loc[mask, nd].std(ddof=1)
                bad = (Z.abs() > 3).any(axis=1).to_numpy()
                nc = ncor[mask]
                outl.append(dict(region=reg_kr, year=year, cls=cls, n=int(mask.sum()), n_outlier_3sigma=int(bad.sum()),
                                 frac_outlier=float(bad.mean()),
                                 acc_outliers=float(nc[bad].mean() / 4) if bad.any() else np.nan,
                                 acc_others=float(nc[~bad].mean() / 4),
                                 frac_label_changed_outliers=float(m.label_changed.to_numpy()[mask][bad].mean()) if bad.any() else np.nan,
                                 frac_label_changed_others=float(m.label_changed.to_numpy()[mask][~bad].mean())))
            ax = axs[r, c]
            ax.set_facecolor(SURF)
            for cls in ("논", "밭"):
                d = X.loc[y == cls, nd]
                mu, sd = d.mean().to_numpy(), d.std(ddof=1).to_numpy()
                q1, med, q3 = d.quantile(.25).to_numpy(), d.median().to_numpy(), d.quantile(.75).to_numpy()
                ax.fill_between(MONTHS, mu - 3 * sd, mu + 3 * sd, color=COL[cls], alpha=.10, lw=0)
                ax.fill_between(MONTHS, q1, q3, color=COL[cls], alpha=.35, lw=0)
                ax.plot(MONTHS, med, color=COL[cls], lw=2.2, label=f"{cls} (n={int((y == cls).sum()):,})")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color=GRID, lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=SEC)
            ax.set_xticks(MONTHS)
            ax.set_xticklabels([f"{mm}월" for mm in MONTHS])
            ax.set_title(f"{reg_kr} {year}", color=INK, fontsize=12, loc="left", fontweight="bold")
            if c == 0:
                ax.set_ylabel("NDVI", color=SEC)
            ax.legend(frameon=False, labelcolor=SEC, loc="lower center", ncol=2)
    fig.suptitle("월별 NDVI 필지 간 분포: 선=중앙값, 진한 띠=사분위(Q1~Q3), 연한 띠=평균±3σ", color=INK, fontsize=13,
                 x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / "class_ndvi_curves.png", dpi=150, facecolor=SURF)
    pd.DataFrame(stats).to_csv(out / "class_stats.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sep).to_csv(out / "class_separation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(outl).to_csv(out / "class_outliers.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    st = pd.DataFrame(stats)
    t = st[st.feature.isin(["ndvi_m6", "ndvi_m8", "ndvi_max"])]
    print(t[["region", "year", "cls", "feature", "n", "mean", "std", "q1", "median", "q3", "iqr", "cv",
             "frac_outside_3sigma"]].round(3).to_string(index=False))
    sp_ = pd.DataFrame(sep)
    print("\n논-밭 Cohen's d (NDVI 월별 평균 / 전체 특징 평균 / 최대):")
    sp_["is_ndvi"] = sp_.feature.str.startswith("ndvi_m")
    print(sp_.groupby(["region", "year"]).apply(lambda g: pd.Series({
        "d_ndvi_월평균": g[g.is_ndvi].cohens_d.mean(), "d_전체평균": g.cohens_d.mean(), "d_최대": g.cohens_d.max(),
        "iqr겹침_ndvi평균": g[g.is_ndvi].iqr_overlap.mean()})).round(3).to_string())
    print("\n3σ 이탈 필지(월별 NDVI 중 하나라도):")
    print(pd.DataFrame(outl).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
