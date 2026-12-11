"""권역(기후 군집 2·3·4) 단위 홀드아웃: 달력 vs GDD(기존/공통) vs 달력+GDD 추가, XGBoost, 벼·콩.
권역 = outputs/kma/region_groups.csv 의 5개 군집 (벼·콩이 모두 충분한 2·3·4 사용).
분할: (a) 한 권역 학습 -> 다른 한 권역 평가 6개 (b) 두 권역 학습 -> 남은 권역 평가 3개.
실행: python experiments/sentinel2/scripts/xgb_gdd_group.py [--seeds 3]"""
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
import xgb_gdd_addon as ad
base = ax.base
warnings.filterwarnings("ignore")
CROPS = ["벼", "콩"]; GROUPS = [2, 3, 4]
GFILE = PATHS.KMA_OUTPUT / "region_groups.csv"

def main():
    p = argparse.ArgumentParser(); p.add_argument("--seeds", type=int, default=3); a = p.parse_args()
    grp = pd.read_csv(GFILE).set_index("region").group
    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.read_parquet(base.SRC, columns=cols)
    for c in ["strategy", "crop", "field_id", "region"]: df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df.crop.isin(CROPS) & df.region.map(grp).isin(GROUPS)]
    regs = sorted(df.region.unique()); ad.REG = regs
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]]
    meta["group"] = meta.region.map(grp)
    print("지역", len(regs)); print(pd.crosstab(meta.group, meta.crop).to_string(), flush=True)
    cal = base.build_features(df, "area")
    feats = {"calendar": cal}
    for name, (tb, w) in {"gdd10": (10, 110.0), "gdd5": (5, 160.0)}.items():
        full = ax.build_gdd_features(df, "area", tb, w, regions=regs)
        k, last = cm.common_bins(tb, w, regs)
        print(name, "지역별 마지막 구간 범위", last.min(), "~", last.max(), "-> 공통 <", k)
        feats[name] = full
        feats[name + "_common"] = full[[c for c in full.columns if int(c.split("_g")[1]) < k]]
    ids = sorted(set.intersection(*[set(f.index) for f in feats.values()]) & set(meta.index))
    meta = meta.loc[ids]
    for kind in ("cum", "inc"):
        feats[f"cal+{kind}10"] = pd.concat([cal.loc[ids], ad.addon(meta.region, 10, kind)], axis=1)
    y = meta.crop.to_numpy(); g = meta.group.to_numpy()
    splits = [((a_,), (b_,)) for a_ in GROUPS for b_ in GROUPS if a_ != b_]
    splits += [(tuple(x for x in GROUPS if x != t), (t,)) for t in GROUPS]
    rows = []
    for trg, teg in splits:
        tr = np.isin(g, trg); te = np.isin(g, teg)
        nte = {c: int((y[te] == c).sum()) for c in CROPS}
        for n, f in feats.items():
            X = f.loc[ids].to_numpy()
            for s in range(a.seeds):
                pr = base.XGB(200, seed=s).fit(X[tr], y[tr]).predict(X[te])
                f1 = f1_score(y[te], pr, labels=CROPS, average=None, zero_division=0)
                rows.append(dict(train="+".join(map(str, trg)), test="+".join(map(str, teg)), features=n, seed=s,
                                 accuracy=accuracy_score(y[te], pr), macroF1=f1.mean(), F1_벼=f1[0], F1_콩=f1[1]))
        print("done", trg, "->", teg, nte, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(PATHS.S2_RESULTS_DIR / "xgb_gdd_split" / "results_group.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    order = list(feats)
    s = r.groupby(["train", "test", "features"], sort=False).macroF1.mean().unstack("features")[order]
    print("\n== 분할별 macro-F1 =="); print(s.round(3).to_string())
    print("\n== 분할별 정확도 =="); print(r.groupby(["train", "test", "features"], sort=False).accuracy.mean().unstack("features")[order].round(3).to_string())
    print("\n== 전체 평균 =="); print(r.groupby("features")[["accuracy", "macroF1", "F1_벼", "F1_콩"]].mean().loc[order].round(3).to_string())
    print("\n시드 sd(분할 평균):", r.groupby(["train", "test", "features"]).macroF1.std().groupby("features").mean().round(3).to_dict())
    for v in order[1:]:
        d = s[v] - s["calendar"]; print(f"{v}: 달력보다 높은 분할 {int((d > 0).sum())}/{len(d)}, 평균차 {d.mean():+.3f}")
if __name__ == "__main__":
    main()
