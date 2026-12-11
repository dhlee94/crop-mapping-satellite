"""전략별로 [대표값 260개] 와 [대표값 + 그 픽셀 집합의 std / q25 / q75 = 1,040개] 를 비교하는 XGBoost 실험.

입력 : data/interim/sentinel2/pixelmatch{,_iqm,_median}/pixelmatch_s2.parquet  (대표값: 10종 전략)
       data/interim/sentinel2/pixelmatch_dist/pixelmatch_s2.parquet            ({full,center,area,pcs3}_{std,q25,q75})
기준 : outputs/sentinel2/xgb_strategy_all/results_all_runs.csv, predictions.csv
       (같은 필지·같은 분할·같은 시드로 이미 돌린 '대표값만' 결과를 다시 쓴다 -> 짝지은 비교)
출력 : outputs/sentinel2/xgb_strategy_dist/

각 전략에 붙는 분포 통계는 그 전략이 쓰는 픽셀 집합에서 계산한 값이다.
  full / iqm_full / median_full      -> full 집합
  center / iqm_center / median_center -> center 집합
  area / wmedian_area                 -> area 집합 (면적 가중 std, 가중 분위수)
  pcs3                                -> pcs3 집합 (3x3)
  pcs1 은 픽셀이 하나뿐이라 분포 통계가 없어 제외한다.

실행: python experiments/sentinel2/scripts/xgb_strategy_dist.py [--skip-region]
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_strategy_compare as base  # noqa: E402  (XGB, build_features, metrics 재사용)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
SRC_BASE = [PATHS.S2_PIXELMATCH_DIR / d / "pixelmatch_s2.parquet" for d in ("pixelmatch", "pixelmatch_iqm", "pixelmatch_median")]
SRC_DIST = PATHS.S2_PIXELMATCH_DIR / "pixelmatch_dist" / "pixelmatch_s2.parquet"
REF = PATHS.S2_RESULTS_DIR / "xgb_strategy_all"
OUT = PATHS.S2_RESULTS_DIR / "xgb_strategy_dist"
SET_OF = {"full": "full", "iqm_full": "full", "median_full": "full",
          "center": "center", "iqm_center": "center", "median_center": "center",
          "area": "area", "wmedian_area": "area", "pcs3": "pcs3"}
STATS = ["std", "q25", "q75"]
INK, INK2, MUTED, GRID, SURFACE = base.INK, base.INK2, base.MUTED, base.GRID, base.SURFACE
C_BASE, C_PLUS = "#898781", "#2a78d6"


def dist_features(df: pd.DataFrame, pix_set: str) -> pd.DataFrame:
    parts = []
    for k in STATS:
        f = base.build_features(df, f"{pix_set}_{k}")
        f.columns = [f"{k}_{c}" for c in f.columns]
        parts.append(f)
    return pd.concat(parts, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-region", action="store_true")
    ap.add_argument("--n-estimators", type=int, default=200)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in SRC_BASE + [SRC_DIST]], ignore_index=True)
    for c in ["strategy", "crop", "field_id", "region"]:
        df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"])

    ref_pred = pd.read_csv(REF / "predictions.csv", index_col=0, encoding="utf-8-sig")
    ids = [str(i) for i in ref_pred.index]                  # 기준 실험과 같은 필지·같은 순서
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]].loc[ids]
    y, grp = meta["crop"], meta["region"]
    print(f"필지 {len(ids)}개 | 작물 {y.value_counts().to_dict()}", flush=True)

    dist = {s: dist_features(df, s).reindex(ids) for s in sorted(set(SET_OF.values()))}
    basef = {s: base.build_features(df, s).reindex(ids) for s in SET_OF}
    for s in dist:
        print(f"  분포통계 {s:6s} {dist[s].shape[1]}개 결측률 {dist[s].isna().mean().mean():.1%}", flush=True)

    rows = []
    for seed in base.SEEDS:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(ids, y))
        for s, ps in SET_OF.items():
            X = np.hstack([basef[s].to_numpy(), dist[ps].to_numpy()])
            pred = np.empty(len(ids), dtype=object)
            t0 = time.time()
            for tr, te in folds:
                pred[te] = base.XGB(a.n_estimators, seed=seed).fit(X[tr], y.iloc[tr]).predict(X[te])
            rows.append(dict(cv="random5fold", seed=seed, strategy=s, **base.metrics(y, pred)))
            print(f"[5-fold seed{seed}] {s:14s} +stats acc {rows[-1]['accuracy']:.4f} macroF1 {rows[-1]['macro_F1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results_all_runs.csv", index=False, encoding="utf-8-sig")

    if not a.skip_region:
        splits = list(LeaveOneGroupOut().split(ids, y, grp))
        for s, ps in SET_OF.items():
            X = np.hstack([basef[s].to_numpy(), dist[ps].to_numpy()])
            pred = np.empty(len(ids), dtype=object)
            t0 = time.time()
            for tr, te in splits:
                pred[te] = base.XGB(a.n_estimators, seed=0).fit(X[tr], y.iloc[tr]).predict(X[te])
            rows.append(dict(cv="leave_one_region_out", seed=0, strategy=s, **base.metrics(y, pred)))
            print(f"[LORO] {s:14s} +stats acc {rows[-1]['accuracy']:.4f} macroF1 {rows[-1]['macro_F1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "results_all_runs.csv", index=False, encoding="utf-8-sig")

    plus = pd.DataFrame(rows)
    ref = pd.read_csv(REF / "results_all_runs.csv")
    ref = ref[ref.strategy.isin(SET_OF)]
    key = ["cv", "seed", "strategy"]
    m = ref.merge(plus, on=key, suffixes=("_base", "_plus"))
    m.to_csv(OUT / "paired_runs.csv", index=False, encoding="utf-8-sig")

    summ = []
    for (cv, s), g in m.groupby(["cv", "strategy"]):
        d = g["macro_F1_plus"] - g["macro_F1_base"]
        summ.append(dict(cv=cv, strategy=s, n_runs=len(g),
                         macroF1_base=g.macro_F1_base.mean(), macroF1_plus=g.macro_F1_plus.mean(),
                         delta=d.mean(), delta_std=d.std() if len(d) > 1 else np.nan,
                         acc_base=g.accuracy_base.mean(), acc_plus=g.accuracy_plus.mean(),
                         **{f"F1_{c}_delta": (g[f"F1_{c}_plus"] - g[f"F1_{c}_base"]).mean() for c in base.CROPS}))
    summ = pd.DataFrame(summ)
    summ["strategy"] = pd.Categorical(summ["strategy"], list(SET_OF))
    summ = summ.sort_values(["cv", "macroF1_plus"], ascending=[True, False])
    summ.to_csv(OUT / "results_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(summ[["cv", "strategy", "macroF1_base", "macroF1_plus", "delta", "delta_std"]].round(4).to_string(index=False))
    plot(summ)
    print("outputs:", OUT)


def plot(summ: pd.DataFrame):
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
    cvs = [c for c in ["random5fold", "leave_one_region_out"] if c in set(summ.cv)]
    ttl = {"random5fold": "필지 무작위 5-fold (3시드 평균)", "leave_one_region_out": "지역 단위 검증 (leave-one-region-out)"}
    fig, axes = plt.subplots(len(cvs), 1, figsize=(15, 4.8 * len(cvs)), constrained_layout=True, squeeze=False)
    for ax, cv in zip(axes[:, 0], cvs):
        t = summ[summ.cv == cv]
        order = [s for s in SET_OF if s in set(t.strategy)]
        t = t.set_index("strategy").loc[order]
        x = np.arange(len(order))
        ax.bar(x - 0.2, t.macroF1_base, 0.38, color=C_BASE, label="대표값만 (260개)", zorder=3)
        ax.bar(x + 0.2, t.macroF1_plus, 0.38, color=C_PLUS, label="+ std, q25, q75 (1,040개)", zorder=3)
        for xi, b, p in zip(x, t.macroF1_base, t.macroF1_plus):
            ax.text(xi - 0.2, b + 0.003, f"{b:.4f}", ha="center", va="bottom", fontsize=8, rotation=90, color=INK2)
            ax.text(xi + 0.2, p + 0.003, f"{p:.4f}", ha="center", va="bottom", fontsize=8, rotation=90, color=INK2)
        lo = min(t.macroF1_base.min(), t.macroF1_plus.min())
        ax.set_ylim(max(0, lo - 0.03), min(1.0, max(t.macroF1_base.max(), t.macroF1_plus.max()) + 0.03))
        ax.set_xticks(x, [base.LABEL[s] for s in order], rotation=15)
        ax.set_ylabel("Macro-F1")
        ax.grid(axis="x", visible=False)
        ax.set_title(ttl[cv], loc="left", fontsize=13, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=11)
    fig.savefig(OUT / "fig_dist_effect.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
