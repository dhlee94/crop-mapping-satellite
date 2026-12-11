"""공통 구간 GDD: 모든 지역이 (2026-10-31까지) 완전히 채우는 구간만 쓴다 -> 구간 도달 여부로 지역을 구별할 수 없다.
달력 / gdd(기존) / gdd(공통 구간) 비교. 실행: python experiments/sentinel2/scripts/xgb_gdd_common.py [--swap] [--seeds 5]"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_gdd_axis as ax
import xgb_gdd_split as sp
base = ax.base
warnings.filterwarnings("ignore")
END = pd.Timestamp(base.END)

def common_bins(tbase, width, regions):
    tab = ax.gdd_cum_table(tbase)[regions]
    tab = tab[tab.index <= END]
    last = np.floor(tab.max() / width).astype(int)      # 지역별 마지막으로 닿는 구간 번호
    return int(last.min()), last                          # 마지막 구간은 부분만 채워지므로 제외 -> < min

def main():
    p = argparse.ArgumentParser(); p.add_argument("--swap", action="store_true"); p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args()
    train_r, test_r = (sp.TEST, sp.TRAIN) if a.swap else (sp.TRAIN, sp.TEST)
    regions = sp.TRAIN + sp.TEST
    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.read_parquet(base.SRC, columns=cols)
    for c in ["strategy", "crop", "field_id", "region"]: df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df.region.isin(regions)]
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]]
    feats = {"calendar": base.build_features(df, "area")}
    for name, (tb, w) in {"gdd10": (10, 110.0), "gdd5": (5, 160.0)}.items():
        full = ax.build_gdd_features(df, "area", tb, w, regions=regions)
        k, last = common_bins(tb, w, regions)
        print(name, "지역별 마지막 구간", last.to_dict(), "-> 공통: 구간 <", k)
        feats[name] = full
        keep = [c for c in full.columns if int(c.split("_g")[1]) < k]
        feats[name + "_common"] = full[keep]
    ids = sorted(set.intersection(*[set(f.index) for f in feats.values()]))
    meta = meta.loc[ids]
    tr = np.array([r in train_r for r in meta.region]); te = np.array([r in test_r for r in meta.region])
    y = meta.crop.to_numpy()
    print("학습", train_r, tr.sum(), "평가", test_r, te.sum())
    rows = []
    for n, f in feats.items():
        X = f.loc[ids].to_numpy()
        for s in range(a.seeds):
            pr = base.XGB(200, seed=s).fit(X[tr], y[tr]).predict(X[te])
            f1 = f1_score(y[te], pr, labels=sp.EVAL_CROPS, average=None, zero_division=0)
            rows.append(dict(time_axis=n, seed=s, n_feat=X.shape[1], accuracy=accuracy_score(y[te], pr), macro_F1_2crop=f1.mean(), F1_벼=f1[0], F1_콩=f1[1]))
    r = pd.DataFrame(rows)
    out = PATHS.S2_RESULTS_DIR / "xgb_gdd_split"; out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / f"results_common_{'swap' if a.swap else 'default'}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(r.groupby("time_axis", sort=False)[["n_feat", "accuracy", "macro_F1_2crop", "F1_벼", "F1_콩"]].agg(["mean"]).round(3).to_string())
    print(r.groupby("time_axis", sort=False).accuracy.std().round(3).to_dict())
if __name__ == "__main__":
    main()
