"""samecrop 14개 분할을 LogReg / RandomForest 로 (달력 vs GDD). 결측은 학습 지역 중앙값으로 대치.
실행: python experiments/sentinel2/scripts/xgb_gdd_samecrop_models.py [--seeds 3]"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse, itertools, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_gdd_axis as ax
import xgb_gdd_common as cm
from xgb_gdd_samecrop import REG, CROPS, short
base = ax.base
warnings.filterwarnings("ignore")
MODELS = {
    "logreg": lambda s: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
    "rf": lambda s: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=s)),
}

def main():
    p = argparse.ArgumentParser(); p.add_argument("--seeds", type=int, default=3); a = p.parse_args()
    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.read_parquet(base.SRC, columns=cols)
    for c in ["strategy", "crop", "field_id", "region"]: df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df.region.isin(REG) & df.crop.isin(CROPS)]
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]]
    feats = {"calendar": base.build_features(df, "area")}
    for name, (tb, w) in {"gdd10": (10, 110.0), "gdd5": (5, 160.0)}.items():
        full = ax.build_gdd_features(df, "area", tb, w, regions=REG)
        k, _ = cm.common_bins(tb, w, REG)
        feats[name] = full
        feats[name + "_common"] = full[[c for c in full.columns if int(c.split("_g")[1]) < k]]
    ids = sorted(set.intersection(*[set(f.index) for f in feats.values()]))
    meta = meta.loc[ids]; y = meta.crop.to_numpy(); reg = meta.region.to_numpy()
    rows = []
    for k in (1, 2, 3):
        for tr_r in itertools.combinations(REG, k):
            tr = np.isin(reg, tr_r); te = ~tr
            for n, f in feats.items():
                X = f.loc[ids].to_numpy()
                for mn, mk in MODELS.items():
                    for s in (range(a.seeds) if mn == "rf" else [0]):
                        pr = mk(s).fit(X[tr], y[tr]).predict(X[te])
                        f1 = f1_score(y[te], pr, labels=CROPS, average=None, zero_division=0)
                        rows.append(dict(model=mn, train="+".join(short(r) for r in tr_r), n_train_regions=k, time_axis=n, seed=s,
                                         accuracy=accuracy_score(y[te], pr), macroF1=f1.mean(), F1_벼=f1[0], F1_콩=f1[1]))
        print("done k =", k, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(PATHS.S2_RESULTS_DIR / "xgb_gdd_split" / "results_samecrop_models.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    order = list(feats)
    for mn in MODELS:
        m = r[r.model == mn]
        s = m.groupby(["train", "n_train_regions", "time_axis"], sort=False).macroF1.mean().unstack("time_axis")[order]
        print(f"\n===== {mn} =====")
        print(s.round(3).to_string())
        print("\n학습 지역 수별"); print(m.groupby(["n_train_regions", "time_axis"]).macroF1.mean().unstack()[order].round(3).to_string())
        print("\n전체 평균"); print(m.groupby("time_axis")[["accuracy", "macroF1", "F1_벼", "F1_콩"]].mean().loc[order].round(3).to_string())
        for v in order[1:]:
            d = s[v] - s["calendar"]; print(f"{v}: 달력보다 높은 분할 {int((d > 0).sum())}/14, 평균차 {d.mean():+.3f}")
if __name__ == "__main__":
    main()
