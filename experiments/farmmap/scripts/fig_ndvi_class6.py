"""클래스별(논/밭/과수/시설/비경지/인삼) 5~10월 월별 NDVI, 2026 영상만. PNG 6장: 중앙값 + 25~75% 띠. 패널 = 안성/해남."""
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
COL = {"논": "#1baf7a", "밭": "#eb6834", "과수": "#7b3fa0", "시설": "#1c5cab", "비경지": "#898781", "인삼": "#b8860b"}
FM = str(PATHS.FARMMAP_OUT)
R = FM + r"\results_matched_v2"
M = [5, 6, 7, 8, 9, 10]
REG = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}
OUT = FM + r"\figures"

def monthly(reg):
    p = str(PATHS.FARMMAP_WORK) + "/stats/aoi_other_" + reg + "_2026/aoi_other_" + reg + "_2026_stats_10m.csv"
    d = pd.read_csv(p, dtype={"field_id": str}, encoding="utf-8-sig")
    d = d[d.valid_frac >= .5].copy()
    d["m"] = pd.to_datetime(d["date"]).dt.month
    d = d[d.m.isin(M)]
    g = d.groupby(["crop", "field_id", "m"])["ndvi"].median().unstack("m")
    return g.reindex(columns=M)

W = pd.read_csv(R + r"\per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
data = {}
for reg, kr in REG.items():
    w = W[W.region == kr].sort_values("field_id").reset_index(drop=True)
    X = pd.read_csv(R + "/feature_matrix_" + reg + "_2026.csv", dtype={"field_id": str}, encoding="utf-8-sig").set_index("field_id").loc[w.field_id]
    D = X[[f"ndvi_m{m}" for m in M]]; D.columns = M
    for cls in ("논", "밭"):
        data[(cls, reg)] = D[(w["label_2026"] == cls).to_numpy()]
    o = monthly(reg)
    for cls, g in o.groupby(level=0):
        data[(cls, reg)] = g.droplevel(0)
classes = ["논", "밭", "과수", "시설", "비경지", "인삼"]
print({k: len(v) for k, v in data.items()})
for cls in classes:
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURF, sharey=True)
    for ax, (reg, kr) in zip(axs, REG.items()):
        ax.set_facecolor(SURF)
        d = data.get((cls, reg))
        if d is not None and len(d):
            ax.fill_between(M, d.quantile(.25), d.quantile(.75), color=COL[cls], alpha=.28, lw=0)
            ax.plot(M, d.median(), color=COL[cls], lw=3, marker="o", ms=6, label=f"중앙값 (n={len(d):,}, 띠=25~75%)")
            ax.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left")
        else:
            ax.text(.5, .5, "해당 필지 없음", transform=ax.transAxes, ha="center", color=SEC, fontsize=14)
        ax.set_title(kr, fontsize=15, fontweight="bold", color=INK, loc="left")
        ax.grid(color=GRID, lw=.7); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.set_xticks(M); ax.set_xticklabels([f"{m}월" for m in M], fontsize=12, color=SEC)
        ax.tick_params(axis="y", colors=SEC, labelsize=11); ax.set_ylim(0, 1)
    axs[0].set_ylabel("NDVI", color=SEC, fontsize=13)
    fig.suptitle(f"{cls}: 월별 NDVI (2026 영상)", fontsize=17, fontweight="bold", color=INK, x=.02, ha="left")
    fig.subplots_adjust(left=.07, right=.98, top=.86, bottom=.1, wspace=.06)
    fig.savefig(OUT + f"/ndvi_class_{cls}.png", dpi=150, facecolor=SURF); plt.close(fig)
