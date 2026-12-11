"""XGBoost 기반 Boruta (그림자 변수 방식) 직접 구현.

왜 직접 구현하나: 기존 `boruta` 패키지는 NaN 을 처리하지 못하고(우리 feature 결측 약 13%), 느리다.

알고리즘
  1. 남은 feature 마다 값을 행 방향으로 섞은 "그림자 변수"를 만든다 (NaN 위치도 같이 섞임).
  2. [진짜 + 그림자] 로 XGBoost 를 학습해 중요도(gain 또는 TreeSHAP)를 구한다.
  3. 진짜 feature 가 그림자 중요도의 perc 분위수보다 크면 hit.
  4. 반복 t 회 후 hit 수 h 에 대해 이항검정(p=0.5)
       P(X >= h) 가 작으면 채택(confirmed), P(X <= h) 가 작으면 기각(rejected). 다중검정은 Benjamini-Hochberg(FDR).
  5. 기각된 feature 는 이후 반복에서 뺀다. 미확정(tentative)은 계속 반복한다.
perc=100 이 원래 Boruta(그림자 최댓값)이고, feature 가 수백 개면 너무 엄격해서 기본은 95 로 둔다.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import binom
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight


def _importance(model: xgb.XGBClassifier, X: np.ndarray, n_feat: int, kind: str) -> np.ndarray:
    booster = model.get_booster()
    if kind == "gain":
        sc = booster.get_score(importance_type="total_gain")
        out = np.zeros(n_feat)
        for k, v in sc.items():
            out[int(k[1:])] = v
        return out
    # TreeSHAP: 평균 |SHAP| (학습 데이터 일부 표본). 클래스 합.
    n = min(len(X), 1500)
    rows = np.random.default_rng(0).choice(len(X), n, replace=False)
    c = booster.predict(xgb.DMatrix(X[rows]), pred_contribs=True)       # (n, K, F+1)
    return np.abs(c[..., :n_feat]).mean(axis=0).sum(axis=0)


def _bh_reject(p: np.ndarray, alpha: float) -> np.ndarray:
    """Benjamini-Hochberg: 기각(=유의) 여부 배열."""
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thr = alpha * (np.arange(1, m + 1) / m)
    ok = p[order] <= thr
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    res = np.zeros(m, bool)
    res[order[:k]] = True
    return res


def run_boruta(X: pd.DataFrame, y, n_iter: int = 60, importance: str = "gain", perc: float = 95,
               alpha: float = 0.05, n_estimators: int = 100, max_depth: int = 4, learning_rate: float = 0.1,
               seed: int = 0, n_jobs: int = -1, verbose: bool = True) -> pd.DataFrame:
    names = list(X.columns)
    Xv = X.to_numpy(dtype="float32")
    le = LabelEncoder().fit(y)
    yv = le.transform(y)
    sw = compute_sample_weight("balanced", yv)
    rng = np.random.default_rng(seed)

    n_f = len(names)
    hits = np.zeros(n_f, int)
    trials = np.zeros(n_f, int)
    status = np.zeros(n_f, int)           # 0 tentative, 1 confirmed, -1 rejected
    imp_hist = [[] for _ in range(n_f)]
    sh_hist = []
    t0 = time.time()

    for it in range(1, n_iter + 1):
        active = np.where(status != -1)[0]
        if not (status[active] == 0).any():
            break
        real = Xv[:, active]
        shadow = real.copy()
        for j in range(shadow.shape[1]):
            shadow[:, j] = shadow[rng.permutation(len(shadow)), j]
        Z = np.hstack([real, shadow])
        m = xgb.XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                              subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=n_jobs,
                              random_state=int(rng.integers(1 << 30)), verbosity=0)
        m.fit(Z, yv, sample_weight=sw)
        imp = _importance(m, Z, Z.shape[1], importance)
        ri, si = imp[:len(active)], imp[len(active):]
        thr = np.percentile(si, perc)
        sh_hist.append(thr)
        hit = ri > thr
        hits[active] += hit
        trials[active] += 1
        for a, v in zip(active, ri):
            imp_hist[a].append(v)

        und = np.where(status == 0)[0]
        h, t = hits[und], trials[und]
        p_acc = binom.sf(h - 1, t, 0.5)           # P(X >= h)
        p_rej = binom.cdf(h, t, 0.5)              # P(X <= h)
        acc = _bh_reject(p_acc, alpha)
        rej = _bh_reject(p_rej, alpha) & ~acc
        status[und[acc]] = 1
        status[und[rej]] = -1
        if verbose:
            print(f"[Boruta {it:3d}/{n_iter}] 채택 {int((status == 1).sum()):4d} | 기각 {int((status == -1).sum()):4d} | "
                  f"미확정 {int((status == 0).sum()):4d} | 그림자 {perc:.0f}분위 {thr:.3g} | {time.time() - t0:.0f}s", flush=True)

    res = pd.DataFrame({
        "feature": names,
        "decision": np.select([status == 1, status == -1], ["confirmed", "rejected"], "tentative"),
        "hits": hits, "trials": trials,
        "hit_rate": np.where(trials > 0, hits / np.maximum(trials, 1), np.nan),
        "mean_importance": [np.mean(v) if v else np.nan for v in imp_hist],
    }).set_index("feature")
    res.attrs.update(importance=importance, perc=perc, n_iter_run=it, alpha=alpha)
    return res
