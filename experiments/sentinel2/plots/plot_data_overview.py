"""발표 1번 슬라이드용: 작물별 필지 수와 지역 편중. 실행: python plot_data_overview.py"""
import matplotlib.pyplot as plt
from s2fields.classification import features as base, plotting
plotting.setup()

COL = plotting.CROP_COLORS
_, m = base.build_features(base.load_all())
order = m.crop.value_counts().index
n = m.crop.value_counts()[order]
reg = m.groupby("crop").region.nunique()[order]
top = m.groupby("crop").region.agg(lambda s: s.value_counts().iloc[0] / len(s))[order]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].bar(order, n, color=[COL[c] for c in order])
for i, (c, v) in enumerate(n.items()):
    ax[0].text(i, v, f"{v:,}\n({reg[c]}개 지역)", ha="center", va="bottom")
ax[0].set_ylim(0, n.max() * 1.2); ax[0].set_ylabel("필지 수")
ax[0].set_title(f"작물별 필지 수 (총 {len(m):,}필지, {m.region.nunique()}개 지역)")

ax[1].barh(order[::-1], top[::-1] * 100, color=[COL[c] for c in order[::-1]])
for i, (c, v) in enumerate(top[::-1].items()):
    ax[1].text(v * 100 + 1, i, f"{v:.0%}", va="center")
ax[1].set_xlim(0, 115); ax[1].set_xlabel("가장 큰 한 지역이 차지하는 비율 (%)")
ax[1].set_title("지역 편중: 한 지역에 몰린 정도")
for a in ax:
    plotting.clean_axes(a)
fig.tight_layout(); plotting.save(fig, "slide1_data_overview.png")
