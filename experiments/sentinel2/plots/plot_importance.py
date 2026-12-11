"""발표 8번 슬라이드용: Random Forest feature importance를 밴드 x 시기 히트맵으로. (전체 데이터로 학습, impurity 기반)
실행: python plot_importance.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from s2fields.classification import features as base, plotting
plotting.setup()

X, meta = base.build_features(base.load_all())
bands = base.BANDS["10m"] + base.BANDS["20m"]
tasks = {"5클래스": meta.crop.values, "벼 vs 비벼": np.where(meta.crop == "벼", "벼", "비벼")}

edges = plotting.bin_edges()
lab = [f"{e.month}/{e.day}" for e in edges[:-1]]                     # 구간 시작일
mds = [(e + pd.Timedelta(days=base.STEP / 2)).strftime("%m%d") for e in edges[:-1]]

fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))
out = {}
for ax, (name, y) in zip(axes, tasks.items()):
    rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=base.SEED).fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns)
    M = np.array([[imp[f"{b}_{m}"] for m in mds] for b in bands]) * 100
    out[name] = (imp, M)
    im = ax.imshow(M, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(lab)), lab, rotation=45); ax.set_yticks(range(len(bands)), bands)
    ax.set_xlabel("구간 시작일 (15일 간격)"); ax.set_title(f"{name}: feature importance (%)", loc="left")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= np.percentile(M, 90):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.035)
fig.tight_layout(); plotting.save(fig, "slide8_feature_importance.png")

for name, (imp, M) in out.items():
    print(f"\n[{name}] 상위 8 feature"); print((imp.sort_values(ascending=False).head(8) * 100).round(2).to_string())
    print("밴드별 합(%):", dict(zip(bands, M.sum(1).round(1)))); print("시기별 합(%):", dict(zip(lab, M.sum(0).round(1))))
