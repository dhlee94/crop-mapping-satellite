import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams["font.family"] = "Noto Sans KR"; rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
labels = ["2025 전체", "2026 전체", "UID 공통\n(2026 중복 제외)", "논/밭 공통\n(분석 대상)"]
cols = ["#86b6ef", "#1c5cab", "#898781", "#1a4f93"]
data = {"안성 서운": [7414, 7383, 7074, 5466], "해남 산이": [8229, 8387, 7853, 6867]}
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=SURF)
for ax, (reg, v) in zip(axs, data.items()):
    ax.set_facecolor(SURF)
    y = range(len(v))[::-1]
    ax.barh(list(y), v, color=cols, height=.62)
    for yi, vi in zip(y, v):
        ax.text(vi + max(v) * .015, yi, f"{vi:,}", va="center", fontsize=14, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=13, color=INK)
    ax.set_xlim(0, max(v) * 1.18)
    ax.set_title(reg, fontsize=16, fontweight="bold", color=INK, loc="left")
    ax.set_xlabel("필지 수", fontsize=12, color=SEC)
    ax.tick_params(axis="x", colors=SEC, labelsize=11); ax.tick_params(axis="y", length=0, pad=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
fig.suptitle("분석 대상 필지: 안성 5,466개, 해남 6,867개 (2026 중복 UID와 논/밭 외 클래스 제거 후)", fontsize=15, color=INK, x=.02, ha="left")
fig.subplots_adjust(left=.13, right=.98, top=.82, bottom=.15, wspace=.48)
fig.savefig(str(PATHS.FARMMAP_OUT / "figures" / "fig1_field_funnel_v2.png"), dpi=150, facecolor=SURF)
