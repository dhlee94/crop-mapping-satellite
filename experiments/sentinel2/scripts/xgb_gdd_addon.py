"""달력 15일 구간(260 feature) 위에 구간별 GDD feature 를 얹는다 (지역·구간 단위 값, 필지가 속한 지역의 AWS 기준).
  cum{T}: 구간 끝 시점의 누적 GDD (2025-10-01부터, Tbase T)   inc{T}: 그 구간 안에서 쌓인 GDD
같은 14개 분할(연천·이천·화순·나주, 벼·콩), 모델 XGB / RF / LogReg.  실행: python experiments/sentinel2/scripts/xgb_gdd_addon.py [--seeds 3]"""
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
from xgb_gdd_samecrop import REG, CROPS, short
from xgb_gdd_samecrop_models import MODELS
base = ax.base
warnings.filterwarnings("ignore")
MODELS = {"xgb": lambda s: base.XGB(200, seed=s), **MODELS}

def addon(meta_regions: pd.Series, tbase: int, kind: str) -> pd.DataFrame:
    tab = ax.gdd_cum_table(tbase)
    edges = pd.date_range(base.START, base.END, freq=f"{base.STEP}D")
    nb = len(edges) - 1
    out = {}
    for r in REG:
        c = tab[r].reindex(pd.date_range(base.START, base.END)).ffill()
        end = np.array([c.loc[edges[k + 1] - pd.Timedelta(days=1)] for k in range(nb)])
        start = np.array([0.0] + list(end[:-1]))
        out[r] = end if kind == "cum" else end - start
    cols = [f"{kind}{tbase}_b{k:02d}" for k in range(nb)]
    return pd.DataFrame([out[r] for r in meta_regions], index=meta_regions.index, columns=cols)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--seeds", type=int, default=3); a = p.parse_args()
    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.read_parquet(base.SRC, columns=cols)
    for c in ["strategy", "crop", "field_id", "region"]: df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df.region.isin(REG) & df.crop.isin(CROPS)]
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]]
    cal = base.build_features(df, "area")
    ids = sorted(set(cal.index) & set(meta.index)); meta = meta.loc[ids]; cal = cal.loc[ids]
    feats = {"calendar": cal}
    for tb in (10, 5):
        for kind in ("cum", "inc"):
            feats[f"cal+{kind}{tb}"] = pd.concat([cal, addon(meta.region, tb, kind)], axis=1)
    y = meta.crop.to_numpy(); reg = meta.region.to_numpy()
    print({n: f.shape[1] for n, f in feats.items()}, flush=True)
    rows = []
    for k in (1, 2, 3):
        for tr_r in itertools.combinations(REG, k):
            tr = np.isin(reg, tr_r); te = ~tr
            for n, f in feats.items():
                X = f.to_numpy()
                for mn, mk in MODELS.items():
                    for s in (range(a.seeds) if mn != "logreg" else [0]):
                        pr = mk(s).fit(X[tr], y[tr]).predict(X[te])
                        f1 = f1_score(y[te], pr, labels=CROPS, average=None, zero_division=0)
                        rows.append(dict(model=mn, train="+".join(short(r) for r in tr_r), n_train_regions=k, features=n, seed=s,
                                         accuracy=accuracy_score(y[te], pr), macroF1=f1.mean(), F1_벼=f1[0], F1_콩=f1[1]))
        print("done k =", k, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(PATHS.S2_RESULTS_DIR / "xgb_gdd_split" / "results_addon.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    order = list(feats)
    for mn in MODELS:
        m = r[r.model == mn]
        s = m.groupby(["train", "n_train_regions", "features"], sort=False).macroF1.mean().unstack("features")[order]
        print(f"\n===== {mn} =====")
        print(s.round(3).to_string())
        print("\n학습 지역 수별"); print(m.groupby(["n_train_regions", "features"]).macroF1.mean().unstack()[order].round(3).to_string())
        print("\n전체 평균"); print(m.groupby("features")[["accuracy", "macroF1", "F1_벼", "F1_콩"]].mean().loc[order].round(3).to_string())
        for v in order[1:]:
            d = s[v] - s["calendar"]; print(f"{v}: 달력보다 높은 분할 {int((d > 0).sum())}/14, 평균차 {d.mean():+.3f}")
if __name__ == "__main__":
    main()
