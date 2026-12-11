"""같은 작물(벼·콩)이 모두 있는 지역끼리만 지역 분할 평가: 달력 vs GDD(기존/공통 구간).
지역: 연천·이천·화순·나주 (벼·콩 각 16개 이상). 학습 지역 부분집합(크기 1~3) -> 나머지 전부 평가 (14개 분할).
벼/콩 2분류. 실행: python experiments/sentinel2/scripts/xgb_gdd_samecrop.py [--seeds 3]"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse, itertools, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_gdd_axis as ax
import xgb_gdd_common as cm
base = ax.base
warnings.filterwarnings("ignore")
REG = ["경기 연천군", "경기 이천시", "전남 화순군", "전남 나주시"]
CROPS = ["벼", "콩"]
short = lambda r: r.split()[1][:2]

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
        k, last = cm.common_bins(tb, w, REG)
        print(name, last.to_dict(), "공통 구간 <", k)
        feats[name] = full
        feats[name + "_common"] = full[[c for c in full.columns if int(c.split("_g")[1]) < k]]
    ids = sorted(set.intersection(*[set(f.index) for f in feats.values()]))
    meta = meta.loc[ids]; y = meta.crop.to_numpy(); reg = meta.region.to_numpy()
    print(pd.crosstab(meta.region, meta.crop).to_string())
    rows = []
    for k in (1, 2, 3):
        for tr_r in itertools.combinations(REG, k):
            tr = np.isin(reg, tr_r); te = ~tr
            for n, f in feats.items():
                X = f.loc[ids].to_numpy()
                for s in range(a.seeds):
                    pr = base.XGB(200, seed=s).fit(X[tr], y[tr]).predict(X[te])
                    f1 = f1_score(y[te], pr, labels=CROPS, average=None, zero_division=0)
                    rows.append(dict(train="+".join(short(r) for r in tr_r), n_train_regions=k, time_axis=n, seed=s,
                                     accuracy=accuracy_score(y[te], pr), macroF1=f1.mean(), F1_벼=f1[0], F1_콩=f1[1]))
        print("done k =", k, flush=True)
    r = pd.DataFrame(rows)
    out = PATHS.S2_RESULTS_DIR / "xgb_gdd_split"; r.to_csv(out / "results_samecrop.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    s = r.groupby(["train", "n_train_regions", "time_axis"], sort=False).macroF1.mean().unstack("time_axis")[list(feats)]
    print("\n== 분할별 macro-F1 (벼·콩) =="); print(s.round(3).to_string())
    print("\n== 학습 지역 수별 평균 =="); print(r.groupby(["n_train_regions", "time_axis"]).macroF1.mean().unstack()[list(feats)].round(3).to_string())
    print("\n== 전체 평균 =="); print(r.groupby("time_axis")[["accuracy", "macroF1", "F1_벼", "F1_콩"]].mean().loc[list(feats)].round(3).to_string())
    for v in feats:
        if v != "calendar":
            d = s[v] - s["calendar"]; print(f"{v}: 달력보다 높은 분할 {int((d > 0).sum())}/{len(d)}, 평균차 {d.mean():+.3f}, 중앙값차 {d.median():+.3f}")
if __name__ == "__main__":
    main()
