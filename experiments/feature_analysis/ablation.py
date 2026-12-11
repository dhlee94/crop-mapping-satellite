"""제거 실험: 묶음(지수 / 계절 / 통계 종류)을 빼고 다시 학습해 Macro-F1 이 실제로 얼마나 떨어지는지 본다.

SHAP / Boruta 는 "모델이 무엇을 썼나"이고, 제거 실험은 "빼면 성능이 정말 떨어지나"이다.
상관 높은 변수(NDVI 와 EVI, 인접 구간)가 서로 대신할 수 있으면 SHAP 이 커도 빼도 성능이 유지된다.
같은 분할·시드로 모든 구성을 비교한다(짝지은 비교).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from treeshap import fit_xgb


def cv_macro_f1(X: np.ndarray, y: pd.Series, seeds=(0, 1), n_estimators=200, n_jobs=-1) -> list[float]:
    out = []
    for s in seeds:
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            m, le = fit_xgb(X[tr], y.iloc[tr], s, n_estimators, n_jobs=n_jobs)
            pred[te] = le.inverse_transform(m.predict(X[te]))
        out.append(f1_score(y, pred, average="macro"))
    return out


def run_ablation(X: pd.DataFrame, y: pd.Series, table: pd.DataFrame, dims=("index", "season", "stat"),
                 seeds=(0, 1), n_estimators=200, n_jobs=-1, verbose=True) -> pd.DataFrame:
    Xv = X.to_numpy(dtype="float32")
    base = cv_macro_f1(Xv, y, seeds, n_estimators, n_jobs)
    rows = [dict(kind="all", group="전체", n_features=X.shape[1], macro_F1=np.mean(base), delta=0.0, delta_std=0.0)]
    if verbose:
        print(f"[ablation] 전체 macro-F1 {np.mean(base):.4f}", flush=True)
    for dim in dims:
        for g in table[dim].unique():
            keep = (table.loc[X.columns, dim] != g).to_numpy()
            if keep.sum() == 0:
                continue
            sc = cv_macro_f1(Xv[:, keep], y, seeds, n_estimators, n_jobs)
            d = np.array(sc) - np.array(base)
            rows.append(dict(kind=f"{dim} 제거", group=g, n_features=int(keep.sum()), macro_F1=np.mean(sc),
                             delta=d.mean(), delta_std=d.std(ddof=1) if len(d) > 1 else np.nan))
            if verbose:
                print(f"[ablation] {dim} 제거 {g}: macro-F1 {np.mean(sc):.4f} (Δ {d.mean():+.4f})", flush=True)
    return pd.DataFrame(rows)


def run_subset(X: pd.DataFrame, y: pd.Series, subsets: dict[str, list[str]], seeds=(0, 1), n_estimators=200,
               n_jobs=-1, verbose=True) -> pd.DataFrame:
    """feature 부분집합별 성능 (예: Boruta 채택 변수만). 주의: 선택이 전체 데이터로 이뤄져 CV 가 낙관적이다."""
    rows = []
    for name, cols in subsets.items():
        if not cols:
            continue
        sc = cv_macro_f1(X[cols].to_numpy(dtype="float32"), y, seeds, n_estimators, n_jobs)
        rows.append(dict(subset=name, n_features=len(cols), macro_F1=np.mean(sc), std=np.std(sc, ddof=1) if len(sc) > 1 else np.nan))
        if verbose:
            print(f"[subset] {name}: {len(cols)}개 macro-F1 {np.mean(sc):.4f}", flush=True)
    return pd.DataFrame(rows)
