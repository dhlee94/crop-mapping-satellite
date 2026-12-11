"""이진 분류: 벼 vs 비벼(배추+콩). Random Forest.
필지 단위 5-fold CV와 지역 단위(leave-one-region-out) 검증을 함께 본다.
실행: python binary_classify.py
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from s2fields.classification import features as base
base.setup_plot()

warnings.filterwarnings("ignore")
X, meta = base.build_features(base.load_all())
y = np.where(meta.crop == "벼", "벼", "비벼(배추+콩)")
y = pd.Series(y, index=meta.index)
g = meta["region"]
print(y.value_counts(), "\n")

rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=base.SEED)
p_field = cross_val_predict(rf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=base.SEED))
p_region = cross_val_predict(rf, X, y, cv=LeaveOneGroupOut(), groups=g)

print("[필지 5-fold CV]\n", classification_report(y, p_field, digits=3))
print("[지역 단위 leave-one-region-out]\n", classification_report(y, p_region, digits=3))
rows = [{"region": r, "n": len(i), "crops": ",".join(sorted(meta.crop[i].unique())),
         "accuracy": accuracy_score(y[i], p_region[y.index.get_indexer(i)])}
        for r, i in g.groupby(g).groups.items()]
res = pd.DataFrame(rows).round(3); print(res.to_string(index=False))
res.to_csv(base.OUT / "binary_region_cv.csv", index=False)

# 세부 작물별로 어디서 틀리는지
err = pd.DataFrame({"crop": meta.crop, "region": g, "ok": p_region == y})
print("\n[지역 검증 세부 작물별 정확도]\n", err.groupby("crop").ok.mean().round(3))

fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
labels = ["벼", "비벼(배추+콩)"]
for a, p, t in zip(ax, (p_field, p_region), ("필지 5-fold CV", "지역 단위 검증")):
    ConfusionMatrixDisplay(confusion_matrix(y, p, labels=labels), display_labels=labels).plot(ax=a, colorbar=False)
    a.set_title(t)
fig.tight_layout(); fig.savefig(base.OUT / "binary_confusion_matrix.png", dpi=140)
