"""그림 1: 개념도 - 같은 생육 곡선이 달력축에서는 지역마다 어긋나고 GDD축에서는 정렬되지만, 축의 끝이 지역마다 다르다.
NDVI 곡선 모양은 모식도(가상), 날짜↔누적 GDD 대응은 실제 2026 AWS 자료(GDD10, 1/1부터)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_gdd_axis as ax
base = ax.base
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
CA, CB = "#eb6834", "#2a78d6"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
cum = pd.read_parquet(PATHS.KMA_GDD_FILE)
A, B = "전남 해남군", "강원 태백시"
d = pd.date_range("2026-04-01", "2026-10-31")
g = {r: cum.loc[d, f"{r}|10"].to_numpy() for r in (A, B)}
ndvi = lambda x: 0.2 + 0.65 * np.exp(-((x - 1500) / 520) ** 2)       # 모식도: 가상의 생육 곡선(GDD의 함수)
pk = {r: d[int(np.argmin(np.abs(g[r] - 1500)))] for r in (A, B)}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 8.6), gridspec_kw=dict(hspace=0.6))
for a in (a1, a2):
    for s in ("top", "right", "left"): a.spines[s].set_visible(False)
    a.spines["bottom"].set_color(GRID); a.tick_params(length=0, colors=MUTED, labelsize=9.5); a.set_yticks([]); a.set_ylim(0.1, 1.05)
# 위: 달력축
for r, c in ((A, CA), (B, CB)):
    a1.plot(d, ndvi(g[r]), color=c, lw=3, solid_capstyle="round")
    a1.plot([pk[r]] * 2, [0.1, ndvi(1500)], color=c, lw=1.2, ls=(0, (3, 3)))
a1.xaxis.set_major_locator(mdates.MonthLocator()); a1.xaxis.set_major_formatter(mdates.DateFormatter("%m월"))
for e in pd.date_range("2026-04-01", "2026-10-31", freq="15D"): a1.axvline(e, color=GRID, lw=1, zorder=0)
a1.annotate("", xy=(pk[B], 0.96), xytext=(pk[A], 0.96), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.5))
a1.text(pk[A] + (pk[B] - pk[A]) / 2, 0.985, f"같은 생육 단계(정점)가 약 {(pk[B]-pk[A]).days}일 어긋남 → 다른 15일 구간", ha="center", fontsize=10.5, color=INK)
a1.text(pd.Timestamp("2026-09-22"), 0.47, "해남 (따뜻한 지역)", color=CA, fontsize=10.5, fontweight="bold"); a1.text(pd.Timestamp("2026-09-25"), 0.64, "태백 (고랭지)", color=CB, fontsize=10.5, fontweight="bold")
a1.set_title("① 달력 15일 축: 같은 작물이라도 지역에 따라 생육 곡선이 날짜상 어긋난다", loc="left", fontsize=12.5, color=INK, pad=14, fontweight="bold")
a1.set_xlim(d[0], d[-1])
# 아래: GDD축
x = np.linspace(0, 3000, 600)
for r, c, lab in ((A, CA, "해남"), (B, CB, "태백")):
    end = g[r][-1]; m = x <= end
    a2.plot(x[m], ndvi(x[m]) + (0.012 if r == A else -0.012), color=c, lw=3, solid_capstyle="round")
    a2.plot([end] * 2, [0.1, ndvi(end)], color=c, lw=1.2, ls=(0, (3, 3)))
    a2.text(end + 40, 0.83 if r == B else ndvi(end) + 0.05, f"{lab}: 10/31에\n{end:,.0f}에서 끝", color=c, fontsize=10, va="center", fontweight="bold")
for e in np.arange(0, 3001, 220): a2.axvline(e, color=GRID, lw=1, zorder=0)
a2.set_xlim(0, 3350); a2.set_xlabel("누적 GDD (°C·일, 기준 10°C)", fontsize=10, color=INK2)
a2.annotate("", xy=(1500, 0.97), xytext=(1500, 0.90)); a2.text(900, 0.985, "같은 단계 = 같은 GDD 구간 (정렬됨)", ha="center", fontsize=10.5, color=INK)
a2.set_title("② 공통 GDD 축: 같은 단계가 같은 구간에 놓이지만, 축이 끝나는 위치가 지역마다 다르다", loc="left", fontsize=12.5, color=INK, pad=14, fontweight="bold")
fig.text(0.04, 0.975, "시간축을 달력에서 GDD로 바꾸려는 아이디어", fontsize=16, fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.945, "생육 곡선 모양은 모식도(가상), 날짜와 누적 GDD의 대응은 2026년 해남·태백 AWS 실측. 점선 = 정점 또는 10/31", fontsize=10, color=INK2, va="top")
fig.text(0.04, 0.012, "축이 끝나는 위치(비어 있는 구간)가 지역을 알려 주는 '지문'이 되어 지역 일반화를 해친다 (그림 6, 7 참고)", fontsize=10.5, color=INK, va="bottom")
fig.subplots_adjust(left=0.04, right=0.97, top=0.85, bottom=0.1)
out = PATHS.S2_REPORT_FIGURES / "fig1_concept.png"; fig.savefig(out, dpi=170, facecolor=SURFACE); print(out, {r: (pk[r].date(), round(g[r][-1])) for r in g})
