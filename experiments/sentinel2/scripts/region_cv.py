"""지역 단위 검증(leave-one-region-out): 한 지역을 통째로 빼고 학습 -> 그 지역 예측.
같은 지역 필지끼리는 비슷하므로 필지 무작위 CV보다 엄격한 평가다.
실행: python region_cv.py
"""
import warnings
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import classification_report, accuracy_score
from s2fields.classification import features as base
base.setup_plot()

warnings.filterwarnings("ignore")
X, meta = base.build_features(base.load_all())
y, g = meta["crop"], meta["region"]
rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=base.SEED)
pred = pd.Series(cross_val_predict(rf, X, y, cv=LeaveOneGroupOut(), groups=g), index=y.index)

print("[Leave-one-region-out 전체]\n", classification_report(y, pred, zero_division=0))
rows = []
for r, idx in g.groupby(g).groups.items():
    yt, yp = y[idx], pred[idx]
    rows.append({"region": r, "n": len(idx), "crops": ",".join(sorted(yt.unique())), "accuracy": accuracy_score(yt, yp)})
res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
res.to_csv(base.OUT / "region_cv.csv", index=False)
