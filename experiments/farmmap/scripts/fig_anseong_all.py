import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib import rcParams
rcParams["font.family"] = "Noto Sans KR"; rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
C25, C26 = "#898781", "#1c5cab"
FM = str(PATHS.FARMMAP_OUT)
D = pd.read_csv(FM + r"\results_plain_kfold5_anseong_all.csv", encoding="utf-8-sig")
def acc(g, i, l): return D[(D.group == g) & (D.img == i) & (D.label == l)].sort_values("seed").acc.to_numpy() * 100
fig, axs = plt.subplots(1, 3, figsize=(17, 5.6), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1, 1.1]})
for ax in axs:
    ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=SEC, labelsize=12)
def bars(ax, groups, getter, cols, labels, fmt, txt_off):
    n = len(cols)
    for j, (col, lab) in enumerate(zip(cols, labels)):
        for k, g in enumerate(groups):
            v = getter(g, j); xi = k + (j - (n - 1) / 2) * .36
            ax.bar(xi, v.mean(), .34, color=col, label=lab if k == 0 else None)
            ax.scatter([xi] * len(v), v, color=INK, s=12, zorder=3)
            ax.text(xi, v.mean() + txt_off, fmt(v.mean()), ha="center", color=INK, fontsize=11, va="bottom")
# A: 라벨이 안 바뀐 필지가 대부분인 그룹 (영상·라벨 같은 해)
ax = axs[0]; G = ["서운", "전체"]
bars(ax, G, lambda g, j: acc(g, 2025 + j, 2025 + j), [C25, C26], ["2025", "2026"], lambda x: f"{x:.2f}", .12)
ax.set_ylim(90, 94); ax.set_xticks(range(2)); ax.set_xticklabels(["서운 5,466", "서운+추가84\n(5,550)"], fontsize=12, color=INK)
ax.set_ylabel("정확도 (%)", color=SEC, fontsize=12); ax.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left", ncol=2)
ax.set_title("A. 영상·라벨 같은 해", fontsize=14, fontweight="bold", color=INK, loc="left")
# B: 라벨 변경 필지 2x2
ax = axs[1]; G = ["변경 95개"]
for k, (iy, lab_) in enumerate(((2025, "영상 2025"), (2026, "영상 2026"))):
    for j, (ly, col) in enumerate(((2025, C25), (2026, C26))):
        v = acc("변경 95개", iy, ly); xi = k + (j - .5) * .36
        ax.bar(xi, v.mean(), .34, color=col, label=f"라벨 {ly}" if k == 0 else None)
        ax.scatter([xi] * 3, v, color=INK, s=12, zorder=3)
        ax.text(xi, v.max() + 2.5, f"{v.mean():.1f}", ha="center", color=INK, fontsize=11)
ax.axhline(50, color=SEC, lw=.8, ls="--"); ax.text(1.55, 51, "50%", color=SEC, fontsize=10, ha="right")
ax.set_ylim(0, 100); ax.set_xticks(range(2)); ax.set_xticklabels(["영상 2025", "영상 2026"], fontsize=12, color=INK)
ax.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left", ncol=2)
ax.set_title("B. 라벨이 바뀐 95개 필지", fontsize=14, fontweight="bold", color=INK, loc="left")
# C: 효과 분해 (서운 vs 전체)
ax = axs[2]; cols = {"서운": "#eb6834", "전체": "#1baf7a"}; names = ["영상 효과\n(라벨 2025)", "라벨 효과\n(영상 2026)", "총 변화"]
fs = [lambda g: acc(g, 2026, 2025) - acc(g, 2025, 2025), lambda g: acc(g, 2026, 2026) - acc(g, 2026, 2025), lambda g: acc(g, 2026, 2026) - acc(g, 2025, 2025)]
for j, (g, lab) in enumerate((("서운", "서운 5,466"), ("전체", "서운+추가84"))):
    for i, f in enumerate(fs):
        v = f(g); xi = i + (j - .5) * .36
        ax.bar(xi, v.mean(), .34, color=cols[g], label=lab if i == 0 else None)
        ax.scatter([xi] * 3, v, color=INK, s=12, zorder=3)
        ax.text(xi, (v.max() + .07) if v.mean() >= 0 else (v.min() - .07), f"{v.mean():+.2f}", ha="center", va="bottom" if v.mean() >= 0 else "top", color=INK, fontsize=11)
ax.axhline(0, color=INK, lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=11, color=INK)
ax.set_ylim(-1, 1.3); ax.set_ylabel("정확도 변화 (%p)", color=SEC, fontsize=12)
ax.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left")
ax.set_title("C. 2025→2026 변화 분해", fontsize=14, fontweight="bold", color=INK, loc="left")
fig.suptitle("안성: 서운 + 라벨변경 추가 84개 · 일반 5-fold · RF · v2 · 5~10월 (점=시드 3개)", fontsize=16, fontweight="bold", color=INK, x=.02, ha="left")
fig.subplots_adjust(left=.05, right=.985, top=.85, bottom=.14, wspace=.22)
fig.savefig(FM + r"\figures\anseong_all_plain5.png", dpi=150, facecolor=SURF)
