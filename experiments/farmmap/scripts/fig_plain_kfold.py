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
D = pd.read_csv(FM + r"\results_plain_kfold5.csv", encoding="utf-8-sig")
REG = ["안성 서운", "해남 산이"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), facecolor=SURF, gridspec_kw={"width_ratios": [1.1, 1]})
# 패널1: 정확도 (영상=라벨 같은 해), 시드 3개 점
for ax in (a1, a2):
    ax.set_facecolor(SURF); ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=SEC, labelsize=12)
x = np.arange(2)
for j, (yr, col) in enumerate(((2025, C25), (2026, C26))):
    m, pts = [], []
    for kr in REG:
        v = D[(D.region == kr) & (D.img == yr) & (D.label == yr)].sort_values("seed").acc.to_numpy() * 100
        m.append(v.mean()); pts.append(v)
    xs = x + (j - .5) * .36
    a1.bar(xs, m, .34, color=col, label=f"{yr}")
    for xi, v, mm in zip(xs, pts, m):
        a1.scatter([xi] * 3, v, color=INK, s=14, zorder=3)
        a1.text(xi, 95.1, f"{mm:.2f}", ha="center", color=INK, fontsize=12)
a1.set_ylim(90, 96.6); a1.set_xticks(x); a1.set_xticklabels(REG, fontsize=13, color=INK)
a1.set_ylabel("정확도 (%)  · 점=시드 3개", color=SEC, fontsize=12)
a1.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left", ncol=2)
a1.set_title("일반 5-fold 정확도 (영상·라벨 같은 해)", fontsize=14, fontweight="bold", color=INK, loc="left")
# 패널2: 효과 분해
def acc(kr, i, l, sd=None):
    q = D[(D.region == kr) & (D.img == i) & (D.label == l)]
    return q.set_index("seed").acc * 100
eff = {"영상 효과\n(라벨 2025 고정)": lambda kr: acc(kr, 2026, 2025) - acc(kr, 2025, 2025),
       "라벨 효과\n(영상 2026 고정)": lambda kr: acc(kr, 2026, 2026) - acc(kr, 2026, 2025),
       "총 변화": lambda kr: acc(kr, 2026, 2026) - acc(kr, 2025, 2025)}
cols = {"안성 서운": "#eb6834", "해남 산이": "#1baf7a"}
for j, kr in enumerate(REG):
    for i, (nm, f) in enumerate(eff.items()):
        v = f(kr).to_numpy(); xi = i + (j - .5) * .36
        a2.bar(xi, v.mean(), .34, color=cols[kr], label=kr if i == 0 else None)
        a2.scatter([xi] * 3, v, color=INK, s=14, zorder=3)
        a2.text(xi, v.mean() + (.06 if v.mean() >= 0 else -.06), f"{v.mean():+.2f}", ha="center",
                va="bottom" if v.mean() >= 0 else "top", color=INK, fontsize=11)
a2.axhline(0, color=INK, lw=.8)
a2.set_xticks(range(3)); a2.set_xticklabels(list(eff), fontsize=11, color=INK)
a2.set_ylim(-.9, .9); a2.set_ylabel("정확도 변화 (%p)", color=SEC, fontsize=12)
a2.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left")
a2.set_title("2025 → 2026 변화 분해", fontsize=14, fontweight="bold", color=INK, loc="left")
fig.suptitle("일반 5-fold (80%/20%) · RF · v2 특징 · 5~10월", fontsize=16, fontweight="bold", color=INK, x=.02, ha="left")
fig.subplots_adjust(left=.07, right=.98, top=.86, bottom=.14, wspace=.2)
fig.savefig(FM + r"\figures\plain_kfold5.png", dpi=150, facecolor=SURF)
