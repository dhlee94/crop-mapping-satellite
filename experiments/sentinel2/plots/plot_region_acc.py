"""발표 6번 슬라이드용: 지역별 정확도 (지역 단위 검증). 5클래스 vs 벼/비벼.
region_cv.csv, binary_region_cv.csv 사용 (n >= MIN_N 인 지역만). 실행: python plot_region_acc.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from s2fields.classification import features as base, plotting
plotting.setup()

MIN_N = 20
a = pd.read_csv(base.OUT / "region_cv.csv").rename(columns={"accuracy": "acc5"})
b = pd.read_csv(base.OUT / "binary_region_cv.csv")[["region", "accuracy"]].rename(columns={"accuracy": "accb"})
d = a.merge(b, on="region"); d = d[d.n >= MIN_N].sort_values("n")
print(d.to_string(index=False))

only = lambda c: c in ("콩", "배추", "마늘", "양파", "벼")  # 단일 작물 지역
RED, ORG, BLU = "#d1495b", "#f4a259", "#4a7bd0"
col = lambda crops: RED if crops in ("양파", "마늘") else ORG if crops == "배추" else BLU
fig, ax = plt.subplots(1, 2, figsize=(15, 7.5), sharey=True)
for a_, k, t in zip(ax, ("acc5", "accb"), ("5클래스", "벼 vs 비벼")):
    a_.barh(d.region, d[k], color=[col(c) for c in d.crops])
    for i, (v, n) in enumerate(zip(d[k], d.n)):
        a_.text(v + .01, i, f"{v:.2f}", va="center", fontsize=11)
    a_.set_xlim(0, 1.12); a_.set_title(f"{t}: 지역별 정확도", loc="left")
    a_.axvline(.5, color="#ddd", lw=.8, zorder=0); plotting.clean_axes(a_)
ax[0].set_yticks(range(len(d)), [f"{r} ({c.replace(',', '·')}, {n:,})" for r, c, n in zip(d.region, d.crops, d.n)])
ax[0].set_xlabel("정확도 (그 지역을 빼고 학습)"); ax[1].set_xlabel("정확도 (그 지역을 빼고 학습)")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=BLU, label="벼·콩 (여러 지역에 있음)"), Patch(fc=RED, label="마늘·양파 (다른 지역에 거의 없음)"), Patch(fc=ORG, label="배추 (다른 지역에 있어도 실패)")],
           loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .05, 1, 1)); plotting.save(fig, "slide6_region_accuracy.png")
