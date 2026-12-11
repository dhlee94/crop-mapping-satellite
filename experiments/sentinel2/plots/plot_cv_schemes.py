"""발표 4번 슬라이드용: 필지 단위 5-fold vs 지역 단위(leave-one-region-out) 분할 모식도.
행 = 지역, 사각형 = 필지(색 = 작물). 굵은 테두리+해치 = 테스트. 실행: python plot_cv_schemes.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from s2fields.classification import plotting
plotting.setup()

COL = plotting.CROP_COLORS
REGIONS = [("경기 연천", {"벼": 8, "콩": 4}), ("전남 화순", {"벼": 6, "콩": 4}),
           ("전남 고흥", {"양파": 10}), ("경북 의성", {"마늘": 10}), ("충북 괴산", {"배추": 10})]
fields = [(r, c) for r, comp in REGIONS for c, k in comp.items() for _ in range(k)]
rows = {r: [c for rr, c in fields if rr == r] for r, _ in REGIONS}
rng = np.random.default_rng(3)


def draw(ax, test_fn, title, sub):
    for i, (r, crops) in enumerate(rows.items()):
        y = len(rows) - 1 - i
        ax.text(-0.4, y + .5, r, ha="right", va="center")
        for j, c in enumerate(crops):
            t = test_fn(i, j)
            ax.add_patch(Rectangle((j, y + .08), .84, .84, fc=COL[c], alpha=1 if t else .45,
                                   ec="k" if t else "none", lw=2.2 if t else 0, hatch="////" if t else None))
    ax.set_xlim(-3.4, 12.5); ax.set_ylim(-.2, len(rows) + .2); ax.axis("off")
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold")
    ax.text(-3.4, -.9, sub, va="top", fontsize=12, linespacing=1.5)


fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
test_idx = {(i, j) for i, (r, cs) in enumerate(rows.items()) for j in range(len(cs)) if rng.random() < .2}
draw(axes[0], lambda i, j: (i, j) in test_idx,
     "A. 필지 단위 5-fold", "필지를 무작위로 나눔 (테스트 20%)\n→ 같은 지역의 다른 필지가 학습에 들어감\n→ 지역 특성(기후, 촬영 타일)을 학습해도 점수가 오름")
draw(axes[1], lambda i, j: i == 2,
     "B. 지역 단위 (leave-one-region-out)", "지역 하나를 통째로 테스트 (예: 고흥)\n→ 처음 보는 지역에 적용하는 상황을 재현\n→ 고흥에만 있는 양파는 학습에 아예 없음")
fig.legend(handles=[Patch(fc=c, label=k) for k, c in COL.items()] + [Patch(fc="w", ec="k", hatch="////", label="테스트 필지 (흐린 색 = 학습)")],
           loc="lower center", ncol=6, frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 1)); plotting.save(fig, "slide4_cv_schemes.png")
