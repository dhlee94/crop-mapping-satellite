"""매칭 전략(full / center / area / pcs1 / pcs3)별로 같은 조건에서 XGBoost 작물 분류를 학습해 비교.

입력 : data/interim/sentinel2/pixelmatch/pixelmatch_s2.parquet
feature : 필지마다 [Table 3 분광지수 10종] x [15일 구간 START~END] 의 구간 평균 (유효 관측만, 없으면 NaN)
          -> 10 x 26 = 260개. XGBoost 가 NaN 을 직접 처리한다. 생육계절 지표는 쓰지 않음.
평가 :
  (1) 필지 무작위 5-fold (Stratified) x 3 시드  -> 평균 ± 표준편차
      * 전략 간 같은 분할을 쓴다 (짝지은 비교)
  (2) 지역 단위 검증 (leave-one-region-out) -> 한 지역을 통째로 빼고 학습, 그 지역 예측
공정성 : 전략만 다르고 feature 구성, 유효 기준(valid_frac>=0.5), 모델 설정, 분할, 시드가 모두 같다.

실행: python experiments/sentinel2/scripts/xgb_strategy_compare.py [--skip-region]
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
SRC = PATHS.S2_PIXELMATCH_DIR / "pixelmatch" / "pixelmatch_s2.parquet"
SRC2 = PATHS.S2_PIXELMATCH_DIR / "pixelmatch_iqm" / "pixelmatch_s2.parquet"
SRC3 = PATHS.S2_PIXELMATCH_DIR / "pixelmatch_median" / "pixelmatch_s2.parquet"
OUT = PATHS.S2_RESULTS_DIR / "xgb_strategy_all"
STRATS = ["full", "center", "area", "pcs1", "pcs3", "iqm_center", "iqm_full",
          "median_center", "median_full", "wmedian_area"]
LABEL = {"full": "Full-pixels", "center": "Pixel-center", "area": "Area-weighted",
         "pcs1": "PCS 1×1", "pcs3": "PCS 3×3",
         "iqm_center": "IQM center", "iqm_full": "IQM full",
         "median_center": "Median center", "median_full": "Median full", "wmedian_area": "Weighted median"}
COLOR = {"full": "#2a78d6", "center": "#eb6834", "area": "#1baf7a", "pcs1": "#eda100", "pcs3": "#e87ba4",
         "iqm_center": "#6250d6", "iqm_full": "#008300",
         "median_center": "#e34948", "median_full": "#0b0b0b", "wmedian_area": "#898781"}
CROPS = ["벼", "콩", "배추", "마늘", "양파"]
INDICES = ["NDVI", "EVI", "NDRE", "MCARI", "LSWI", "PSRI", "EBI", "BSI", "NDSVI", "NDRI"]
START, END, STEP = "2025-10-01", "2026-10-31", 15
MIN_VALID = 0.5
SEEDS = [0, 1, 2]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


class XGB(BaseEstimator, ClassifierMixin):
    """라벨 재부여(fold 에 없는 작물 대응) + fold 안에서 클래스 불균형 보정."""

    def __init__(self, n_estimators=200, max_depth=4, learning_rate=0.1, seed=0):
        self.n_estimators, self.max_depth, self.learning_rate, self.seed = n_estimators, max_depth, learning_rate, seed

    def fit(self, X, y):
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.m_ = XGBClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                learning_rate=self.learning_rate, subsample=0.8, colsample_bytree=0.8,
                                tree_method="hist", n_jobs=-1, random_state=self.seed, verbosity=0)
        self.m_.fit(X, self.le_.transform(y), sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.m_.predict(X))


def build_features(df: pd.DataFrame, strategy: str):
    d = df[df.strategy == strategy]
    d = d[d.valid_frac >= MIN_VALID].copy()
    edges = pd.date_range(START, END, freq=f"{STEP}D")
    d["bin"] = pd.cut(d["date"], edges, right=False, labels=False)
    d = d.dropna(subset=["bin"])
    d["bin"] = d["bin"].astype(int)
    nb = len(edges) - 1
    g = d.groupby(["field_id", "bin"])[INDICES].mean()
    wide = g.unstack("bin").reindex(columns=pd.MultiIndex.from_product([INDICES, range(nb)]))
    wide.columns = [f"{i}_b{b:02d}" for i, b in wide.columns]
    return wide


def metrics(y, p):
    out = {"accuracy": accuracy_score(y, p), "macro_F1": f1_score(y, p, average="macro")}
    f = f1_score(y, p, average=None, labels=CROPS, zero_division=0)
    out.update({f"F1_{c}": v for c, v in zip(CROPS, f)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-region", action="store_true", help="지역 단위 검증 생략 (빠른 시험)")
    ap.add_argument("--n-estimators", type=int, default=200)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *INDICES]
    df = pd.concat([pd.read_parquet(SRC, columns=cols), pd.read_parquet(SRC2, columns=cols),
                    pd.read_parquet(SRC3, columns=cols)], ignore_index=True)
    for c in ["strategy", "crop", "field_id", "region"]:
        df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"])
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]]

    feats = {s: build_features(df, s) for s in STRATS}
    ids = sorted(set.intersection(*[set(f.index) for f in feats.values()]))
    meta = meta.loc[ids]
    y, grp = meta["crop"], meta["region"]
    print(f"필지 {len(ids)}개 | feature {feats['area'].shape[1]}개 | 작물 분포 {y.value_counts().to_dict()}", flush=True)
    for s in STRATS:
        print(f"  {s:6s} feature 결측률 {feats[s].loc[ids].isna().mean().mean():.1%}", flush=True)

    rows, oof = [], {}
    # (1) 필지 무작위 5-fold x 3 시드 ------------------------------------------------
    for seed in SEEDS:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(ids, y))
        for s in STRATS:
            X = feats[s].loc[ids].to_numpy()
            pred = np.empty(len(ids), dtype=object)
            t0 = time.time()
            for tr, te in folds:
                pred[te] = XGB(a.n_estimators, seed=seed).fit(X[tr], y.iloc[tr]).predict(X[te])
            rows.append(dict(cv="random5fold", seed=seed, strategy=s, **metrics(y, pred)))
            oof[(f"random5fold_seed{seed}", s)] = pred
            print(f"[5-fold seed{seed}] {s:6s} acc {rows[-1]['accuracy']:.4f} macroF1 {rows[-1]['macro_F1']:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # (2) leave-one-region-out ---------------------------------------------------------
    if not a.skip_region:
        splits = list(LeaveOneGroupOut().split(ids, y, grp))
        for s in STRATS:
            X = feats[s].loc[ids].to_numpy()
            pred = np.empty(len(ids), dtype=object)
            t0 = time.time()
            for tr, te in splits:
                pred[te] = XGB(a.n_estimators, seed=0).fit(X[tr], y.iloc[tr]).predict(X[te])
            rows.append(dict(cv="leave_one_region_out", seed=0, strategy=s, **metrics(y, pred)))
            oof[("leave_one_region_out", s)] = pred
            print(f"[LORO] {s:6s} acc {rows[-1]['accuracy']:.4f} macroF1 {rows[-1]['macro_F1']:.4f} ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results_all_runs.csv", index=False, encoding="utf-8-sig")
    summ = res.groupby(["cv", "strategy"]).agg(["mean", "std"]).drop(columns="seed")
    summ.columns = [f"{a_}_{b}" for a_, b in summ.columns]
    summ = summ.reset_index()
    summ["strategy"] = pd.Categorical(summ["strategy"], STRATS)
    summ = summ.sort_values(["cv", "strategy"])
    summ.to_csv(OUT / "results_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in oof.items()}, index=ids).assign(
        crop=y.values, region=grp.values).to_csv(OUT / "predictions.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(summ[["cv", "strategy", "accuracy_mean", "accuracy_std", "macro_F1_mean", "macro_F1_std"]].round(4).to_string(index=False))

    plot(summ)
    print("outputs:", OUT)


def plot(summ):
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
    cvs = [c for c in ["random5fold", "leave_one_region_out"] if c in set(summ["cv"])]
    title = {"random5fold": "필지 무작위 5-fold (3시드 평균 ± 표준편차)", "leave_one_region_out": "지역 단위 검증 (leave-one-region-out)"}
    metr = [("macro_F1", "Macro-F1"), ("accuracy", "Accuracy")] + [(f"F1_{c}", f"F1 {c}") for c in CROPS]
    fig, axes = plt.subplots(len(cvs), 1, figsize=(15, 4.6 * len(cvs)), constrained_layout=True, squeeze=False)
    for ax, cv in zip(axes[:, 0], cvs):
        t = summ[summ.cv == cv].set_index("strategy")
        w = 0.8 / len(STRATS)
        for j, s in enumerate(STRATS):
            x = np.arange(len(metr)) + (j - (len(STRATS) - 1) / 2) * w
            v = [t.loc[s, f"{m}_mean"] for m, _ in metr]
            e = [t.loc[s, f"{m}_std"] if cv == "random5fold" else 0 for m, _ in metr]
            ax.bar(x, v, width=w - 0.03, color=COLOR[s], label=LABEL[s], zorder=3)
            if cv == "random5fold":
                ax.errorbar(x, v, yerr=e, fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=4)
            for xi, vi in zip(x, v):
                ax.text(xi, vi + 0.012 + (max(e) if cv == "random5fold" else 0) * 0.5, f"{vi:.3f}", ha="center", va="bottom",
                        fontsize=7.5, color=INK2, rotation=90)
        ax.set_xticks(np.arange(len(metr)), [n for _, n in metr])
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="x", visible=False)
        ax.set_title(title[cv], loc="left", fontsize=13, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=11)
    fig.savefig(OUT / "fig_xgb_strategy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
