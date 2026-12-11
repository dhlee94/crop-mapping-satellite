"""슬라이드 7: 영상 효과 vs 라벨 효과 그래프.
영상 효과 = 같은 2025 라벨, 영상 2025->2026 / 라벨 효과 = 같은 2026 영상, 라벨 2025->2026 (둘의 합 = 전체 변화 2026-2025)
오른쪽: 해남에서 라벨이 바뀐 378개만의 라벨 효과(2026 영상).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

rcParams["font.family"] = "Noto Sans KR"; rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
IMG, LAB = "#1c5cab", "#eb6834"
FM = str(PATHS.FARMMAP_OUT)
EXPS = [("RF 5-fold", "results_label_swap"), ("RF 3-fold", "results_label_swap_k3"), ("5~6월만\n(RF 5-fold)", "results_may_jun"),
        ("안성 1:1\n언더샘플링", "results_undersample_anseong_k3"), ("LogReg 3-fold", "results_label_swap_k3_logreg")]


def eff(folder):
    s = pd.read_csv(f"{FM}/{folder}/summary.csv", encoding="utf-8-sig")
    g = s.groupby(["region", "imagery_year", "label_year"]).accuracy.mean().unstack([1, 2]) * 100
    g.columns = [f"i{a}l{b}" for a, b in g.columns]
    out = {}
    for reg, r in g.iterrows():
        out[reg] = dict(img=r.i2026l2025 - r.i2025l2025, lab=r.i2026l2026 - r.i2026l2025, tot=r.i2026l2026 - r.i2025l2025)
    return out


E = {nm: eff(f) for nm, f in EXPS}
fig, axs = plt.subplots(1, 3, figsize=(18, 5.8), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.15, 1.15, .8]))
for ax, reg in zip(axs[:2], ["안성 서운", "해남 산이"]):
    ax.set_facecolor(SURF)
    names = [n for n, _ in EXPS if reg in E[n]]
    x = np.arange(len(names))
    for k, (key, col, lab) in enumerate((("img", IMG, "영상 효과 (2025→2026 영상)"), ("lab", LAB, "라벨 효과 (2025→2026 라벨)"))):
        v = [E[n][reg][key] for n in names]
        ax.bar(x + (k - .5) * .36, v, .34, color=col, label=lab)
        for xi, vi in zip(x + (k - .5) * .36, v):
            ax.text(xi, vi + (.05 if vi >= 0 else -.05), f"{vi:+.2f}", ha="center", va="bottom" if vi >= 0 else "top", fontsize=11, color=INK)
    ax.plot(x, [E[n][reg]["tot"] for n in names], "D", color=INK, ms=7, label="전체 변화 (영상+라벨)", zorder=5)
    ax.axhline(0, color=SEC, lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11, color=INK)
    ax.set_title(reg, fontsize=16, fontweight="bold", color=INK, loc="left")
    ax.set_ylabel("정확도 변화 (%p)", color=SEC, fontsize=12)
    ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=SEC)
axs[0].legend(frameon=False, fontsize=11, labelcolor=SEC, loc="lower left")
axs[0].set_ylim(-1.6, 0.7)
axs[1].set_ylim(-0.4, 3.6)

# 라벨이 바뀐 해남 378개의 라벨 효과
ax = axs[2]; ax.set_facecolor(SURF)
vals = []
for nm, f, V in (("RF 5-fold", "results_label_swap", 4), ("RF 3-fold", "results_label_swap_k3", 2), ("LogReg 3-fold", "results_label_swap_k3_logreg", 2)):
    w = pd.read_csv(f"{FM}/{f}/per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    w = w[(w.region == "해남 산이") & (w.label_changed == 1)]
    vals.append((nm, ((w.n_correct_img2026_lab2026 - w.n_correct_img2026_lab2025) / V).mean() * 100, len(w)))
x = np.arange(3)
cols = ["#1a6e4f" if v >= 0 else "#b03a2e" for _, v, _ in vals]
ax.bar(x, [v for _, v, _ in vals], .55, color=cols)
for xi, (_, v, _) in zip(x, vals):
    ax.text(xi, v + (.15 if v >= 0 else -.15), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=13, color=INK)
ax.axhline(0, color=SEC, lw=1)
ax.set_ylim(-2.8, 5.8)
ax.set_xticks(x); ax.set_xticklabels([n for n, _, _ in vals], fontsize=11, color=INK)
ax.set_title(f"해남, 라벨이 바뀐 {vals[0][2]}개만\n라벨 효과 (2026 영상)", fontsize=14, fontweight="bold", color=INK, loc="left")
ax.set_ylabel("정확도 변화 (%p)", color=SEC, fontsize=12)
ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors=SEC)
fig.suptitle("2025→2026 정확도 변화: 영상 효과와 라벨 효과", fontsize=18, fontweight="bold", color=INK, x=.015, ha="left")
fig.subplots_adjust(left=.05, right=.99, top=.78, bottom=.17, wspace=.28)
fig.savefig(f"{FM}/figures/slide7_effects.png", dpi=150, facecolor=SURF)
print(vals)
