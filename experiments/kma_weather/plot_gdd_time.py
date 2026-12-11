"""누적 GDD(기준 10°C)를 시간(월)축으로. 2025 | 2026 두 패널, 지역은 얇은 선, 그룹 평균은 굵은 선.
입력: outputs/kma/gdd_daily_cum.parquet, outputs/kma/region_groups.csv"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
# 카테고리 슬롯 1~5 (validate_palette.js 통과; 연한 색 대비 경고 -> 선 끝 직접 라벨로 보완)
COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4"}
NAMES = {1: "1 남해안·제주", 2: "2 중남부 내륙 평야", 3: "3 서남해안", 4: "4 중부 내륙·북부", 5: "5 고랭지·북부"}

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

cum = pd.read_parquet(PATHS.KMA_OUTPUT / "gdd_daily_cum.parquet")
cum = cum[[c for c in cum.columns if c.endswith("|10")]]
cum.columns = [c.split("|")[0] for c in cum.columns]
grp = pd.read_csv(PATHS.KMA_OUTPUT / "region_groups.csv").set_index("region").group

fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True, facecolor=SURFACE)
for ax, year in zip(axes, (2025, 2026)):
    ax.set_facecolor(SURFACE)
    y = cum[cum.index.year == year]
    for g in range(1, 6):
        regs = [r for r in y.columns if grp[r] == g]
        for r in regs:
            ax.plot(y.index, y[r], color=COLORS[g], lw=1, alpha=0.35, zorder=2)
    ends = {}
    for g in range(1, 6):
        m = y[[r for r in y.columns if grp[r] == g]].mean(axis=1)
        ax.plot(m.index, m, color=COLORS[g], lw=2.6, zorder=4, solid_capstyle="round")
        ends[g] = (m.index[-1], m.iloc[-1])
    # 선 끝 라벨: 값 순으로 정렬해 최소 간격(GAP)을 확보 (겹침 방지), 원래 위치와는 가는 선으로 연결
    GAP = 135
    order = sorted(ends, key=lambda g: -ends[g][1])
    ypos, prev = {}, None
    for g in order:
        v = ends[g][1]
        ypos[g] = v if prev is None or prev - v >= GAP else prev - GAP
        prev = ypos[g]
    for g in order:
        x, v = ends[g]
        ax.annotate(f"{NAMES[g].split(' ', 1)[1]}  {v:,.0f}", xy=(x, v), xytext=(x + pd.Timedelta(days=9), ypos[g]), color=INK, fontsize=8.5,
                    va="center", ha="left", zorder=5, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=COLORS[g], lw=1, shrinkA=0, shrinkB=2))
    ax.set_title(f"{year}" + ("  (12/9까지)" if year == 2026 else ""), loc="left", fontsize=11, color=INK2, pad=8)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m"))
    ax.set_xlim(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31"))
    ax.grid(True, axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0, colors=MUTED, labelsize=9)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9)
    ax.set_xlabel("월", color=INK2, fontsize=9.5)
axes[0].set_ylabel("누적 GDD (°C·일), 1/1부터, 기준 10°C", color=INK2, fontsize=9.5)
axes[0].set_ylim(0, 3150)

handles = [plt.Line2D([0], [0], color=COLORS[g], lw=2.6, label=NAMES[g]) for g in range(1, 6)]
fig.legend(handles=handles, loc="lower center", ncols=5, frameon=False, fontsize=9.5, labelcolor=INK2, bbox_to_anchor=(0.5, 0.0))
fig.text(0.02, 0.975, "누적 GDD는 4월에 시작해 6~8월에 가장 가파르게 쌓이고, 10월 이후엔 거의 멈춘다", fontsize=14, fontweight="bold", color=INK, va="top")
fig.text(0.02, 0.935, "얇은 선 = 31개 지역(가장 가까운 AWS 관측소), 굵은 선 = 그룹 평균, 선 끝 숫자 = 해당 해 누적값", fontsize=9.5, color=INK2, va="top")
fig.subplots_adjust(left=0.07, right=0.87, top=0.86, bottom=0.17, wspace=0.46)
out = PATHS.KMA_OUTPUT / "gdd_cumulative_time.png"
fig.savefig(out, dpi=150, facecolor=SURFACE)
print(out)
