"""fig2_class_ratio.png, fig3_class_change.png 재작성 (Noto Sans KR, '밭' 글자 잘림 방지)."""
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
NONG, BAT = "#1baf7a", "#eb6834"
FM = str(PATHS.FARMMAP_OUT)
m = pd.read_csv(str(PATHS.FARMMAP_WORK / "farmmap_fields_meta.csv"), dtype={"field_id": str}, encoding="utf-8-sig")
REG = list(m["region"].unique())          # [안성 서운, 해남 산이] 순서
REG = sorted(REG, key=lambda r: 0 if r.startswith("안") else 1)

# ---- fig2: 논/밭 비율 (필지 수, 면적) ----
fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=SURF)
rows = [(r, y) for r in REG for y in (2025, 2026)]
ypos = [0, 1, 2.6, 3.6]
for ax, (ttl, mode) in zip(axs, (("필지 수 기준", "n"), ("면적 기준", "a"))):
    ax.set_facecolor(SURF)
    for (r, y), yp in zip(rows, ypos):
        d = m[m.region == r]
        lab = d[f"label_{y}"]
        if mode == "n":
            nong = (lab == "논").mean()
        else:
            a = d[f"area_{y}_m2"]; nong = a[lab == "논"].sum() / a.sum()
        ax.barh(yp, nong * 100, color=NONG, height=.7)
        ax.barh(yp, (1 - nong) * 100, left=nong * 100, color=BAT, height=.7, edgecolor=SURF, linewidth=2)
        ax.text(nong * 50, yp, f"논 {nong*100:.1f}%", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
        ax.text(nong * 100 + (1 - nong) * 50, yp, f"밭 {(1-nong)*100:.1f}%", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
    ax.set_yticks(ypos); ax.set_yticklabels([f"{r} {y}" for r, y in rows], fontsize=13, color=INK)
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels([f"{t}%" for t in (0, 25, 50, 75, 100)], color=SEC, fontsize=11)
    ax.tick_params(axis="y", length=0, pad=8)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_title(ttl, fontsize=16, fontweight="bold", color=INK, loc="left")
fig.suptitle("논/밭 비율은 2025와 2026이 사실상 같다 (안성은 밭 필지가 약 2배, 면적은 논이 약 51%)", fontsize=15, color=INK, x=.02, ha="left")
fig.subplots_adjust(left=.13, right=.98, top=.80, bottom=.1, wspace=.4)
fig.savefig(FM + r"\figures\fig2_class_ratio_v2.png", dpi=150, facecolor=SURF)

# ---- fig3: 라벨 변경 ----
ch = m[m.label_changed == 1]
fig, axs = plt.subplots(1, 3, figsize=(15, 5), facecolor=SURF, gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
ax = axs[0]; ax.set_facecolor(SURF)
x = np.arange(2)
for k, (frm, to, col, nm) in enumerate((("밭", "논", NONG, "밭→논"), ("논", "밭", BAT, "논→밭"))):
    v = [((ch.region == r) & (ch.label_2025 == frm) & (ch.label_2026 == to)).sum() for r in REG]
    ax.bar(x + (k - .5) * .38, v, .34, color=col, label=nm)
    for xi, vi in zip(x + (k - .5) * .38, v): ax.text(xi, vi + 3, str(vi), ha="center", fontsize=13, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f"{r}\n(변경 {(ch.region == r).sum()}개, {(ch.region == r).sum() / (m.region == r).sum() * 100:.1f}%)" for r in REG], fontsize=12, color=INK)
ax.set_ylabel("필지 수", color=SEC, fontsize=12); ax.set_title("논/밭이 바뀐 필지 (25→26)", fontsize=15, fontweight="bold", color=INK, loc="left")
ax.legend(frameon=False, fontsize=12, labelcolor=SEC, loc="upper left")
ax.set_ylim(0, 235)

ax = axs[1]; ax.set_facecolor(SURF)
cats = ch["chg_rsn_2026"].fillna("미기재").value_counts().index.tolist()
pal = ["#1a4f93", "#86b6ef", "#898781", "#c9a3e0"]
for i, r in enumerate(REG):
    c = ch[ch.region == r]["chg_rsn_2026"].fillna("미기재").value_counts()
    left = 0
    for j, k in enumerate(cats):
        n = int(c.get(k, 0))
        if n == 0: continue
        w = n / c.sum() * 100
        ax.barh(i, w, left=left, color=pal[j % 4], height=.6, edgecolor=SURF, linewidth=2)
        if w > 12: ax.text(left + w / 2, i, f"{k} {n}", ha="center", va="center", color="white", fontsize=13)
        left += w
ax.set_yticks([0, 1]); ax.set_yticklabels(REG, fontsize=13, color=INK); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0%", "50%", "100%"], color=SEC, fontsize=11)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.set_title("변경 사유 (2026 DB)", fontsize=15, fontweight="bold", color=INK, loc="left")
ax.text(0, 1.75, "작은 구간: " + ", ".join(f"{k} {int(ch['chg_rsn_2026'].fillna('미기재').eq(k).sum())}" for k in cats[1:]) if len(cats) > 1 else "",
        fontsize=11, color=SEC)

ax = axs[2]; ax.set_facecolor(SURF)
yrs = [2020, 2021, 2022, 2023, 2024]
def dist(d):
    y = pd.to_datetime(d["flight_2025_db"], errors="coerce").dt.year
    return np.array([(y == t).mean() * 100 for t in yrs])
wd = .2
for i, r in enumerate(REG):
    alpha = 1 if i == 0 else .55
    ax.bar(np.arange(5) + (i * 2 - 1.5) * wd, dist(m[m.region == r]), wd, color="#898781", alpha=alpha)
    ax.bar(np.arange(5) + (i * 2 - .5) * wd, dist(ch[ch.region == r]), wd, color=BAT, alpha=alpha)
ax.set_xticks(range(5)); ax.set_xticklabels(yrs, fontsize=12, color=SEC); ax.set_ylim(0, 100)
ax.set_ylabel("비율 (%)", color=SEC, fontsize=12)
ax.set_title("2025 DB 라벨의 판독 영상 연도", fontsize=15, fontweight="bold", color=INK, loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#898781", label="전체 필지"), Patch(color=BAT, label="논/밭 바뀐 필지"), Patch(color="#dddddd", label="진함=안성 / 연함=해남")],
          frameon=False, fontsize=11, labelcolor=SEC, loc="upper right")
for a in axs:
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.grid(axis="y", color=GRID, lw=.7) if a is not axs[1] else None
    a.tick_params(colors=SEC)
fig.suptitle("논/밭이 바뀐 필지: 모두 2025-12 영상으로 재판독됨 (2025 DB 라벨은 2020~2021 영상 기반이 대부분이지만 전체 필지와 분포가 비슷)", fontsize=14, color=INK, x=.02, ha="left")
fig.subplots_adjust(left=.06, right=.99, top=.82, bottom=.16, wspace=.3)
fig.savefig(FM + r"\figures\fig3_class_change_v2.png", dpi=150, facecolor=SURF)
