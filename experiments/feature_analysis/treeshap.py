"""TreeSHAP (XGBoost 내장 pred_contribs) — 검증(held-out) 필지에서만 계산한다.

학습 데이터에서 구한 SHAP 은 과적합된 중요도를 보여 주므로, fold 를 나눠 검증 쪽 필지만 설명한다.
  - random : 필지 무작위 Stratified 5-fold
  - region : leave-one-region-out (지역을 통째로 빼고 그 지역 필지를 설명) -> 지역-작물 얽힘 영향 확인용
shap 패키지 없이 XGBoost 의 TreeSHAP(정확한 Shapley 값)을 쓴다. 로그 오즈(margin) 단위.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight


def fit_xgb(X, y, seed=0, n_estimators=200, max_depth=4, learning_rate=0.1, n_jobs=-1):
    le = LabelEncoder().fit(y)
    m = xgb.XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                          subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=n_jobs,
                          random_state=seed, verbosity=0)
    m.fit(X, le.transform(y), sample_weight=compute_sample_weight("balanced", y))
    return m, le


def oof_shap(X: pd.DataFrame, y: pd.Series, region: pd.Series | None = None, mode: str = "random",
             seed: int = 0, n_estimators: int = 200, n_jobs: int = -1):
    """검증 fold 별 TreeSHAP.

    반환: shap (n, K, F) float32 — 행은 X 와 같은 순서(설명 안 된 행은 NaN),
          classes (K), fold_id (n), f1-like 점수는 아님(설명용).
    """
    Xv = X.to_numpy(dtype="float32")
    if mode == "random":
        splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xv, y))
    else:
        splits = list(LeaveOneGroupOut().split(Xv, y, region))
    n, f = Xv.shape
    classes = np.array(sorted(y.unique()))
    shap = np.full((n, len(classes), f), np.nan, dtype="float32")
    fold_id = np.full(n, -1)
    for k, (tr, te) in enumerate(splits):
        m, le = fit_xgb(Xv[tr], y.iloc[tr], seed, n_estimators, n_jobs=n_jobs)
        c = m.get_booster().predict(xgb.DMatrix(Xv[te]), pred_contribs=True)   # (n_te, K_tr, F+1)
        if c.ndim == 2:                       # 2 클래스: 두 번째 클래스의 기여만 나온다 -> 첫 클래스는 부호 반대
            c = np.stack([-c, c], axis=1)
        idx = [list(classes).index(cl) for cl in le.classes_]
        shap[np.ix_(te, idx, np.arange(f))] = c[..., :f]
        fold_id[te] = k
    return shap, classes, fold_id


def mean_abs(shap: np.ndarray) -> np.ndarray:
    """(K, F): 클래스별 평균 |SHAP|. 설명 안 된 행(NaN)은 무시."""
    return np.nanmean(np.abs(shap), axis=0)


def importance_tables(shap, classes, names) -> tuple[pd.Series, pd.DataFrame]:
    per_class = pd.DataFrame(mean_abs(shap).T, index=names, columns=classes)
    overall = per_class.sum(axis=1).rename("mean_abs_shap")
    return overall.sort_values(ascending=False), per_class.loc[overall.sort_values(ascending=False).index]


def fold_stability(shap, fold_id, names, top_k: int = 20) -> pd.DataFrame:
    """fold 별 중요도 순위가 얼마나 일관된가: fold 쌍 Spearman 평균, feature 별 top-k 포함 비율."""
    vecs = []
    for k in sorted(set(fold_id[fold_id >= 0])):
        s = shap[fold_id == k]
        vecs.append(np.nanmean(np.abs(s), axis=0).sum(axis=0))
    V = np.array(vecs)
    rho = [spearmanr(V[i], V[j]).statistic for i in range(len(V)) for j in range(i + 1, len(V))]
    top = np.zeros(V.shape[1])
    for v in V:
        top[np.argsort(-v)[:top_k]] += 1
    out = pd.DataFrame({"top_k_freq": top / len(V), "rank_mean": pd.DataFrame(V).rank(axis=1, ascending=False).mean().to_numpy(),
                        "rank_std": pd.DataFrame(V).rank(axis=1, ascending=False).std().to_numpy()}, index=names)
    out.attrs["fold_spearman_mean"] = float(np.mean(rho)) if rho else np.nan
    out.attrs["n_folds"] = len(V)
    return out
