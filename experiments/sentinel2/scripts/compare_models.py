"""여러 모델 비교: {5클래스, 이진(벼 vs 비벼)} x {필지 5-fold, 지역 leave-one-region-out}.
s2fields.classification.features 의 데이터 로딩·feature 생성을 재사용한다.
실행: python compare_models.py   (지역 CV 때문에 수 분 걸림)
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from s2fields.classification import features as base
base.setup_plot()

warnings.filterwarnings("ignore")
SEED = base.SEED
N = 300  # 트리 개수 (지역 CV가 많은 fit을 하므로 500 -> 300)

class XGBRelabel(BaseEstimator, ClassifierMixin):
    """XGBoost는 라벨이 0..k-1 연속이어야 한다. 지역 CV에서 학습셋에 특정 작물이 통째로 없으면
    번호가 비므로, fold마다 라벨을 다시 매기고 클래스 불균형도 fold 안에서 보정한다."""
    def __init__(self, n_estimators=200, max_depth=4, learning_rate=0.1):
        self.n_estimators, self.max_depth, self.learning_rate = n_estimators, max_depth, learning_rate

    def fit(self, X, y):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.m_ = XGBClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                learning_rate=self.learning_rate, subsample=0.8, colsample_bytree=0.8,
                                n_jobs=-1, random_state=SEED, verbosity=0)
        self.m_.fit(X, self.le_.transform(y), sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.m_.predict(X))


MODELS = {
    "RandomForest": RandomForestClassifier(n_estimators=N, class_weight="balanced", n_jobs=-1, random_state=SEED),
    "ExtraTrees": ExtraTreesClassifier(n_estimators=N, class_weight="balanced", n_jobs=-1, random_state=SEED),
    "XGBoost": XGBRelabel(),
    "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=15, min_child_samples=5,
                               class_weight="balanced", subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=-1),
    "SVM(RBF)": make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced", random_state=SEED)),
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
}


def main():
    X, meta = base.build_features(base.load_all())
    g = meta["region"].values
    tasks = {"5class": meta["crop"].values,
             "binary": np.where(meta["crop"] == "벼", "벼", "비벼")}
    cvs = {"field": (StratifiedKFold(5, shuffle=True, random_state=SEED), None),
           "region": (LeaveOneGroupOut(), g)}

    rows = []
    for tname, ylab in tasks.items():
        y = LabelEncoder().fit_transform(ylab)
        for cname, (cv, groups) in cvs.items():
            for name, m in MODELS.items():
                p = cross_val_predict(m, X, y, cv=cv, groups=groups)
                r = {"task": tname, "cv": cname, "model": name,
                     "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}
                rows.append(r); print(r, flush=True)

    res = pd.DataFrame(rows).round(3)
    res.to_csv(base.OUT / "model_comparison.csv", index=False)
    for (t, c), d in res.groupby(["task", "cv"]):
        print(f"\n[{t} / {c}]\n", d.sort_values("macro_f1", ascending=False)[["model", "accuracy", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
