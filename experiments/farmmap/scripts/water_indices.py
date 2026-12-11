"""밴드별 / 물 지수별 논-밭 분리도 (2025 vs 2026).

월별 밴드 중앙값 특징(feature_matrix)에서 지수를 계산한다 (밴드 값 -> 지수 순서이므로 '지수의 필지 월중앙값'과는 약간 다름).
  NDWI  = (B03 - B08) / (B03 + B08)    개방수면 (McFeeters)
  MNDWI = (B03 - B11) / (B03 + B11)    물/습윤 (SWIR 사용)
  NDMI  = (B08 - B11) / (B08 + B11)    식생·토양 수분 (= LSWI)
  NDVI  = (B08 - B04) / (B08 + B04)
출력: OUT/band_index_separation.csv (특징별 Cohen's d, 연도별), OUT/water_index_curves.png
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
IDX = {"NDWI": ("B03", "B08"), "MNDWI": ("B03", "B11"), "NDMI": ("B08", "B11"), "NDVI": ("B08", "B04")}


def nd(a, b):
    return (a - b) / (a + b)


def add_indices(X):
    X = X.copy()
    for mm in MONTHS:
        for name, (p, q) in IDX.items():
            X[f"{name}_m{mm}"] = nd(X[f"{p}_m{mm}"], X[f"{q}_m{mm}"])
    return X


def cohens_d(v, y):
    a, b = v[y == "논"], v[y == "밭"]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return abs(a.mean() - b.mean()) / sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(PATHS.FARMMAP_OUT / "results_matched"))
    a = ap.parse_args()
    inp = Path(a.inp)
    meta = pd.read_csv(inp / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    rows = []
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), facecolor=SURF)
    curve_idx = ["NDWI", "MNDWI", "NDMI"]
    for r, (reg, reg_kr) in enumerate(REGIONS.items()):
        m = meta[meta["region"] == reg_kr].sort_values("field_id").reset_index(drop=True)
        for year in (2025, 2026):
            X = pd.read_csv(inp / f"feature_matrix_{reg}_{year}.csv", dtype={"field_id": str}, encoding="utf-8-sig")
            X = add_indices(X.set_index("field_id").loc[m["field_id"]].drop(columns=["n_obs"]))
            y = m[f"label_{year}"].to_numpy()
            for f in X.columns:
                if f.startswith(("ndvi_max", "ndvi_mean", "ndvi_std")):
                    continue
                base, mm = f.rsplit("_m", 1)
                rows.append(dict(region=reg_kr, year=year, feature=base, month=int(mm),
                                 cohens_d=cohens_d(X[f].to_numpy(float), y)))
            for c, ix in enumerate(curve_idx):
                ax = axs[r, c]
                ls = "-" if year == 2026 else "--"
                for cls in ("논", "밭"):
                    d = X.loc[y == cls, [f"{ix}_m{mm}" for mm in MONTHS]]
                    ax.plot(MONTHS, d.median().to_numpy(), color=COL[cls], ls=ls, lw=2.2,
                            label=f"{cls} {year}")
                    if year == 2026:
                        ax.fill_between(MONTHS, d.quantile(.25).to_numpy(), d.quantile(.75).to_numpy(),
                                        color=COL[cls], alpha=.18, lw=0)
    for r, reg_kr in enumerate(REGIONS.values()):
        for c, ix in enumerate(curve_idx):
            ax = axs[r, c]
            ax.set_facecolor(SURF)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color=GRID, lw=.6)
            ax.tick_params(colors=SEC)
            ax.axhline(0, color="#c3c2b7", lw=1)
            ax.set_xticks(MONTHS)
            ax.set_xticklabels([f"{mm}월" for mm in MONTHS])
            ax.set_title(f"{reg_kr} · {ix}", color=INK, fontsize=12, loc="left", fontweight="bold")
            if r == 0 and c == 0:
                ax.legend(frameon=False, labelcolor=SEC, fontsize=9, ncol=2)
    fig.suptitle("물 지수 월별 중앙값 (점선=2025, 실선=2026, 띠=2026 사분위)", color=INK, fontsize=13, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(inp / "water_index_curves.png", dpi=150, facecolor=SURF)

    df = pd.DataFrame(rows)
    df.to_csv(inp / "band_index_separation.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    g = df.groupby(["region", "feature", "year"])["cohens_d"].agg(["mean", "max"]).round(2)
    print("특징별 논-밭 Cohen's d (월별 d 의 평균 / 최대)")
    for reg_kr in REGIONS.values():
        t = g.loc[reg_kr].unstack("year")
        t.columns = [f"{a_}_{y}" for a_, y in t.columns]
        t["최대d_변화(26-25)"] = t["max_2026"] - t["max_2025"]
        print(f"\n[{reg_kr}]")
        print(t.sort_values("max_2026", ascending=False).to_string())
    print("\n월별 d (물 지수):")
    w = df[df.feature.isin(curve_idx)].pivot_table(index=["region", "feature", "year"], columns="month",
                                                   values="cohens_d").round(2)
    print(w.to_string())


if __name__ == "__main__":
    main()
