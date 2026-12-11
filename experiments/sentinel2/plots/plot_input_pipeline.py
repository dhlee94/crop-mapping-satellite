"""발표 2번 슬라이드용: 한 필지의 원시 관측 -> 15일 구간 평균 -> 보간 -> feature 행렬.
실행: python plot_input_pipeline.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from s2fields.classification import features as base, plotting
plotting.setup()

BAND = "ndvi"
df = base.load_all()
X, meta = base.build_features(df)

# 예시 필지: 연천 벼 중 실제 관측 구간이 8~10개(= 보간 구간 3~5개)인 필지
edges = plotting.bin_edges()
centers = edges[:-1] + pd.Timedelta(days=base.STEP / 2)
cands = []
for fid, g in df[df.crop == "벼"].groupby("field_id"):
    nb = pd.cut(g.date, edges, labels=False).nunique()
    if 8 <= nb <= 10 and g.region.iloc[0] == "경기 연천군":
        cands.append(fid)
fid = cands[0]
g = df[df.field_id == fid]

# 같은 필지의 필터로 제외된 관측(구름 등)
raw = []
for d in sorted(base.DATA.iterdir()):
    if d.is_dir():
        r = pd.read_csv(next(d.glob("*_stats_10m.csv")), encoding="utf-8-sig",
                        usecols=["date", "field_id", "valid_frac", "ndvi"])
        raw.append(r[r.field_id == fid])
raw = pd.concat(raw); raw["date"] = pd.to_datetime(raw["date"])
raw = raw[(raw.date >= base.START) & (raw.date <= base.END)]
dropped = raw[~raw.date.isin(g.date)]

b = pd.cut(g.date, edges, labels=False)
binmean = g.groupby(b)[BAND].mean().reindex(range(len(centers)))
has_obs = binmean.notna().values
interp = binmean.copy(); interp.index = centers; interp = interp.interpolate(limit_direction="both")

fig = plt.figure(figsize=(15, 8))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.75, wspace=0.18)
ax = fig.add_subplot(gs[0, :])
for e in edges:
    ax.axvline(e, color="#ccc", lw=.8, zorder=0)
ax.scatter(dropped.date, dropped.ndvi.fillna(0), marker="x", color="#999", s=40,
           label=f"① 제외된 관측 (구름 등 valid<0.5, {len(dropped)}건)", zorder=3)
ax.scatter(g.date, g[BAND], color="#e9c46a", edgecolor="k", s=50, label=f"① 사용한 원시 관측 ({len(g)}건)", zorder=4)
ax.plot(centers[has_obs], interp[has_obs], "o", color="#2a6f97", ms=9, label="② 구간 평균 (관측 있는 구간)", zorder=5)
ax.plot(centers[~has_obs], interp[~has_obs], "o", mfc="white", mec="#d62828", ms=9, mew=2,
        label=f"③ 보간으로 채운 구간 ({(~has_obs).sum()}개)", zorder=5)
ax.plot(centers, interp, "-", color="#2a6f97", lw=1.5, alpha=.6, zorder=2)
ax.set_title(f"예시 필지 ({fid}, 벼, 연천): NDVI 시계열 → 15일 구간 13개", loc="left")
ax.set_ylabel("NDVI"); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
ax.set_xlim(pd.Timestamp(base.START) - pd.Timedelta(days=3), pd.Timestamp(base.END) + pd.Timedelta(days=3))
ax.legend(loc="upper center", ncol=2, fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.12))
plotting.clean_axes(ax)

# feature 행렬 모식도 (실제 값 일부)
ax2 = fig.add_subplot(gs[1, 0]); ax2.axis("off")
cols = ["B02_0422", "B02_0507", "…", "ndvi_0621", "…", "B12_1019"]
sub = X.iloc[:3, [X.columns.get_loc(c) if c != "…" else 0 for c in cols]].copy()
cells = [[f"{v:.3f}" if c != "…" else "…" for v, c in zip(row, cols)] for row in sub.values]
rows = [f"필지 {i+1} ({c})" for i, c in enumerate(meta.crop.iloc[:3])]
rows += ["...", f"필지 {len(X):,}"]
cells += [["..."] * len(cols), ["…"] * len(cols)]
t = ax2.table(cellText=cells, rowLabels=rows, colLabels=cols, loc="center", cellLoc="center")
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
ax2.set_title("④ 모델 입력 X: 필지 1개 = 1행", loc="left")

ax3 = fig.add_subplot(gs[1, 1]); ax3.axis("off")
txt = ("입력 X 크기:  %s필지 × 143 feature\n\n"
       "143 = 밴드 11개 × 구간 13개\n"
       "  · 10m  B02 B03 B04 B08 NDVI\n"
       "  · 20m  B05 B06 B07 B8A B11 B12\n"
       "  · 구간: 4/15~10/27, 15일 간격 (비겹침)\n\n"
       "컬럼명 = 밴드_구간중심일  (예: B12_0721 = 7/14~7/28)\n"
       "정답 y = 작물 (5클래스) 또는 벼/비벼 (이진)") % f"{len(X):,}"
ax3.text(0, 0.95, txt, va="top", fontsize=12, linespacing=1.6)
plotting.save(fig, "slide2_input_pipeline.png", bbox_inches="tight")
print(fid, len(g), len(dropped), (~has_obs).sum())
