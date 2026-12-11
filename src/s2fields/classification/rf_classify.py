"""Sentinel-2 필지 통계 -> 작물(콩/배추/벼) Random Forest 분류.

필지 단위로 train/test 를 나눈다 (같은 필지가 양쪽에 들어가지 않게).
실행: s2-rf  (또는 python -m s2fields.classification.rf_classify)
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .features import OUT, SEED, build_features, load_all, setup_plot


def main():
    setup_plot()
    df = load_all()
    X, meta = build_features(df)
    y = meta["crop"]
    print("필지 수:\n", meta.groupby(["crop", "region"]).size(), "\nfeature 수:", X.shape[1])

    rf = lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                        n_jobs=-1, random_state=SEED)
    # 1) hold-out (필지 단위, 클래스 비율 유지)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    model = rf().fit(Xtr, ytr)
    pred = model.predict(Xte)
    print("\n[Hold-out 30%]\n", classification_report(yte, pred, zero_division=0))

    # 2) 5-fold CV (소수 클래스 '콩' 필지가 적어 hold-out만으로는 불안정)
    cv_pred = cross_val_predict(rf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    print("[5-fold CV]\n", classification_report(y, cv_pred, zero_division=0))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = sorted(y.unique())
    ConfusionMatrixDisplay(confusion_matrix(yte, pred, labels=labels), display_labels=labels).plot(ax=ax[0], colorbar=False)
    ax[0].set_title("Hold-out")
    ConfusionMatrixDisplay(confusion_matrix(y, cv_pred, labels=labels), display_labels=labels).plot(ax=ax[1], colorbar=False)
    ax[1].set_title("5-fold CV")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close(fig)

    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", header=["importance"])
    imp.head(20)[::-1].plot.barh(figsize=(7, 6), title="Top 20 feature importance")
    plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150)
    print("\nTop 10 feature:\n", imp.head(10))


if __name__ == "__main__":
    main()
