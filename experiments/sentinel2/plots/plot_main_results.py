"""발표 5번 슬라이드용: 필지 5-fold vs 지역 단위 검증 핵심 결과 (Random Forest).
수치는 rf_classify.py / region_cv.py / binary_classify.py 실행 결과(5,549필지, RF 500 trees)를 옮긴 것.
데이터가 바뀌면 다시 돌려서 아래 값을 갱신할 것.
"""
import numpy as np
import matplotlib.pyplot as plt
from s2fields.classification import plotting
plotting.setup()

C_FIELD, C_REGION = "#8fb3d9", "#d1495b"

# (a) 전체 accuracy
acc = {"5클래스": (0.94, 0.62), "벼 vs 비벼": (0.96, 0.875)}
# (b) 5클래스 작물별 recall: (필지 5-fold, 지역 단위)
rec = {"벼": (0.95, 0.91), "콩": (0.89, 0.77), "배추": (0.94, 0.03), "마늘": (0.89, 0.00), "양파": (0.96, 0.00)}
# (c) 이진 분류 지역 단위: 작물별 정확도
binr = {"콩": 0.944, "양파": 0.907, "벼": 0.897, "배추": 0.777, "마늘": 0.685}

fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1.5, 1.1]})
x = np.arange(len(acc)); w = .36
for k, (lab, col) in enumerate([("필지 5-fold", C_FIELD), ("지역 단위", C_REGION)]):
    v = [a[k] for a in acc.values()]
    b = ax[0].bar(x + (k - .5) * w, v, w, color=col, label=lab)
    for xi, vi in zip(x + (k - .5) * w, v):
        ax[0].text(xi, vi + .01, f"{vi:.2f}", ha="center", fontweight="bold")
ax[0].set_xticks(x, acc.keys()); ax[0].set_ylim(0, 1.25); ax[0].set_ylabel("Accuracy")
ax[0].set_title("(a) 전체 정확도", loc="left"); ax[0].legend(frameon=False, loc="upper center", ncol=2)

x = np.arange(len(rec))
for k, (lab, col) in enumerate([("필지 5-fold", C_FIELD), ("지역 단위", C_REGION)]):
    v = [a[k] for a in rec.values()]
    ax[1].bar(x + (k - .5) * w, v, w, color=col)
    for xi, vi in zip(x + (k - .5) * w, v):
        ax[1].text(xi, vi + .01, f"{vi:.2f}", ha="center", fontsize=11)
ax[1].set_xticks(x, [f"{c}\n({n})" for c, n in zip(rec, ["3,203", "676", "601", "422", "647"])])
ax[1].set_ylim(0, 1.25); ax[1].set_ylabel("Recall")
ax[1].set_title("(b) 5클래스: 작물별 recall", loc="left")
ax[1].text(2.0, 1.12, "마늘·양파: 다른 지역에 거의 없어 학습에서 사라짐\n배추: 다른 지역(괴산↔태백)이 있어도 못 맞힘", ha="center", va="center", fontsize=11, color="#444")

ax[2].barh(list(binr)[::-1], list(binr.values())[::-1], color=C_REGION)
for i, v in enumerate(list(binr.values())[::-1]):
    ax[2].text(v + .01, i, f"{v:.2f}", va="center")
ax[2].set_xlim(0, 1.1); ax[2].set_xlabel("정확도 (지역 단위 검증)")
ax[2].set_title("(c) 벼 vs 비벼: 작물별", loc="left")
for a in ax:
    plotting.clean_axes(a)
fig.tight_layout(); plotting.save(fig, "slide5_main_results.png")
