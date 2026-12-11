"""클래스(논/밭)별 5~10월 월별 NDVI: 중앙값 + 25~75% 범위. 지역 x 연도 (그 해 영상, 그 해 라벨)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams

rcParams["font.family"] = "Noto Sans KR"; rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
NONG, BAT = "#1baf7a", "#eb6834"
FM = str(PATHS.FARMMAP_OUT)
R = FM + r"\results_matched_v2"
M = [5, 6, 7, 8, 9, 10]
REG = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}
W = pd.read_csv(R + r"\per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
fig, axs = plt.subplots(2, 2, figsize=(13, 9), facecolor=SURF, sharey=True, sharex=True)
for r, (reg, kr) in enumerate(REG.items()):
    w = W[W.region == kr].sort_values("field_id").reset_index(drop=True)
    for c, yr in enumerate((2025, 2026)):
        ax = axs[r, c]; ax.set_facecolor(SURF)
        X = pd.read_csv(R + "/feature_matrix_" + reg + "_" + str(yr) + ".csv", dtype={"field_id": str}, encoding="utf-8-sig").set_index("field_id").loc[w.field_id]
        D = X[[f"ndvi_m{m}" for m in M]]
        for cls, col in (("논", NONG), ("밭", BAT)):
            d = D[(w[f"label_{yr}"] == cls).to_numpy()]
            ax.fill_between(M, d.quantile(.25), d.quantile(.75), color=col, alpha=.25, lw=0)
            ax.plot(M, d.median(), color=col, lw=2.8, marker="o", ms=6, label=f"{cls} 중앙값 (n={len(d):,})")
        ax.set_title(f"{kr} · {yr}", fontsize=15, fontweight="bold", color=INK, loc="left")
        ax.grid(color=GRID, lw=.7); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_xticks(M); ax.set_xticklabels([f"{m}월" for m in M], fontsize=12, color=SEC)
        ax.tick_params(axis="y", colors=SEC, labelsize=11)
        ax.set_ylim(0, 1)
        if c == 0: ax.set_ylabel("NDVI", color=SEC, fontsize=13)
        ax.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left")
fig.suptitle("클래스별 월별 NDVI (선=중앙값, 띠=25~75%)", fontsize=18, fontweight="bold", color=INK, x=.02, ha="left")
fig.subplots_adjust(left=.07, right=.98, top=.9, bottom=.07, hspace=.18, wspace=.08)
fig.savefig(FM + r"\figures\ndvi_by_class.png", dpi=150, facecolor=SURF)
