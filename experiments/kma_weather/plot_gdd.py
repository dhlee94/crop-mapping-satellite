"""지역별 생육기(4~10월) GDD(기준 10°C) 2025 -> 2026 덤벨 차트. 입력: outputs/kma/gdd_by_region.csv"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C25, C26 = "#6aa3e8", "#1f5fb0"          # validate_palette.js 통과 (light), 연한 쪽 대비 경고 -> 직접 라벨 + CSV 표로 보완

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(PATHS.KMA_OUTPUT / "gdd_by_region.csv").sort_values("gdd10_2026_apr_oct")
n = len(df)
fig, ax = plt.subplots(figsize=(9, 0.28 * n + 2.2), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
y = range(n)
for yi, (a, b) in zip(y, zip(df.gdd10_2025_apr_oct, df.gdd10_2026_apr_oct)):
    ax.plot([a, b], [yi, yi], color="#c9c8c3", lw=2, solid_capstyle="round", zorder=1)
ax.scatter(df.gdd10_2025_apr_oct, y, s=64, color=C25, edgecolor=SURFACE, linewidth=2, zorder=3, label="2025")
ax.scatter(df.gdd10_2026_apr_oct, y, s=64, color=C26, edgecolor=SURFACE, linewidth=2, zorder=3, label="2026")

ax.set_yticks(list(y))
ax.set_yticklabels([f"{r}" for r in df.region], fontsize=9.5, color=INK2)
ax.xaxis.grid(True, color=GRID, lw=1)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=MUTED, labelsize=9)
ax.set_xlim(1550, 2950)
ax.set_ylim(-0.8, n - 0.2)
ax.set_xlabel("누적 GDD (°C·일), 4/1 ~ 10/31, 기준온도 10°C", color=INK2, fontsize=9.5, labelpad=8)

# 선택적 직접 라벨: 가장 높은/낮은 3곳(2026 값) + 연간 차이가 가장 큰 곳
lab = set(df.index[:3]) | set(df.index[-3:])
lab.add((df.gdd10_2026_apr_oct - df.gdd10_2025_apr_oct).abs().idxmax())
for yi, (idx, r) in zip(y, df.iterrows()):
    if idx in lab:
        hi = max(r.gdd10_2025_apr_oct, r.gdd10_2026_apr_oct)
        ax.text(hi + 14, yi, f"{r.gdd10_2025_apr_oct:.0f} → {r.gdd10_2026_apr_oct:.0f}", va="center", fontsize=8.5, color=INK)

fig.text(0.02, 0.985, "지역별 생육기 GDD: 같은 해에도 최대 1,000°C·일 차이", fontsize=14, fontweight="bold", color=INK, va="top")
fig.text(0.02, 0.955, "가장 가까운 AWS 관측소 기준, (최고+최저)/2 - 10°C, 2026은 4~10월 전체", fontsize=9.5, color=INK2, va="top")
leg = ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK2, handletextpad=0.3, ncols=2)
fig.subplots_adjust(left=0.17, right=0.97, top=1 - 1.1 / (0.28 * n + 2.2), bottom=0.9 / (0.28 * n + 2.2) + 0.02)
out = PATHS.KMA_OUTPUT / "gdd_apr_oct_dumbbell.png"
fig.savefig(out, dpi=160, facecolor=SURFACE)
print(out)
