"""matched_kfold.py + 물 지수 / 시즌 극값 특징 (v2). 절차는 v1 과 동일 (관측 수 맞춤, 같은 fold, RF, 리버스 5-fold, 시드 3회).

추가 특징
  월별  : NDWI / MNDWI / NDMI  (월별 밴드 중앙값에서 계산)
  시즌  : 관측 단위 NDWI·MNDWI·NDMI·NDVI 의 max/min/mean/std/range
  담수  : mndwi_max_may_jul (5~7월 MNDWI 최댓값), ndvi_min_may_jun (5~6월 NDVI 최솟값)
  시기  : mndwi_argmax_doy, ndvi_argmax_doy (최댓값이 나타난 날짜의 day of year)
출력: OUT(기본 results_matched_v2)/ per_field_long.csv, per_field_wide.csv, summary.csv, feature_importance.csv
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
from matched_kfold import match_obs  # noqa: E402
from reverse_kfold import MONTHS, REGIONS, assign_folds, build_features, load_stats, reverse_kfold  # noqa: E402

IDX = {"ndwi": ("B03", "B08"), "mndwi": ("B03", "B11"), "ndmi": ("B08", "B11"), "ndvi_o": ("B08", "B04")}


def nd(a, b):
    return (a - b) / (a + b)


def build_features_v2(d, fields):
    X = build_features(d, fields)
    # 월별 지수: 월별 밴드 중앙값에서
    new = {}
    for mm in MONTHS:
        for name in ("ndwi", "mndwi", "ndmi"):
            p, q = IDX[name]
            new[f"{name}_m{mm}"] = nd(X[f"{p}_m{mm}"], X[f"{q}_m{mm}"])
    X = pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
    # 시즌 극값: 관측 단위 지수
    o = d.copy()
    for name, (p, q) in IDX.items():
        o[name] = nd(o[p], o[q])
    o["doy"] = o["date"].dt.dayofyear
    g = o.groupby("field_id")
    ext = {}
    for name in ("ndwi", "mndwi", "ndmi", "ndvi_o"):
        s = g[name]
        lab = "ndvi" if name == "ndvi_o" else name
        ext[f"{lab}_s_max"], ext[f"{lab}_s_min"] = s.max(), s.min()
        ext[f"{lab}_s_mean"], ext[f"{lab}_s_std"] = s.mean(), s.std()
        ext[f"{lab}_s_range"] = ext[f"{lab}_s_max"] - ext[f"{lab}_s_min"]
    mj = o[o["m"].isin([5, 6, 7])].groupby("field_id")["mndwi"].max()
    nm = o[o["m"].isin([5, 6])].groupby("field_id")["ndvi_o"].min()
    ext["mndwi_max_may_jul"], ext["ndvi_min_may_jun"] = mj, nm
    for key, col in (("mndwi_argmax_doy", "mndwi"), ("ndvi_argmax_doy", "ndvi_o")):
        ok = o.dropna(subset=[col])          # 값이 전부 NaN 인 필지는 argmax 를 구할 수 없음 -> 제외 후 중앙값으로 채움
        ext[key] = ok.loc[ok.groupby("field_id")[col].idxmax(), ["field_id", "doy"]].set_index("field_id")["doy"]
    E = pd.DataFrame(ext).reindex(fields)
    E = E.fillna(E.median())
    return pd.concat([X, E.set_index(X.index)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(PATHS.FARMMAP_WORK))
    ap.add_argument("--out", default=str(PATHS.FARMMAP_OUT / "results_matched_v2"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(Path(a.work) / "farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")

    long_rows, summ, imps = [], [], []
    for reg, reg_kr in REGIONS.items():
        m = meta[meta["region"] == reg_kr].sort_values("field_id").reset_index(drop=True)
        fields = m["field_id"].tolist()
        strata = (m["label_2025"] + m["label_2026"]).to_numpy()
        raw = {y: load_stats(a.work, reg, y) for y in (2025, 2026)}
        for seed in a.seeds:
            d25, d26 = match_obs(raw[2025], raw[2026], seed)
            feats, cols, nobs = {}, None, {}
            for year, d in ((2025, d25), (2026, d26)):
                X = build_features_v2(d, fields)
                nobs[year] = X["n_obs"].to_numpy()
                X = X.drop(columns=["n_obs"])
                cols = list(X.columns)
                if seed == a.seeds[0]:
                    X.to_csv(out / f"feature_matrix_{reg}_{year}.csv", encoding="utf-8-sig")
                feats[year] = X.to_numpy(dtype=float)
            fold = assign_folds(strata, seed)
            for year in (2025, 2026):
                y = m[f"label_{year}"].to_numpy()
                P = reverse_kfold(feats[year], y, fold, seed)
                nc = (P == y[:, None]).sum(1)
                part = pd.DataFrame({"field_id": fields, "region": reg_kr, "year": year, "seed": seed, "label": y,
                                     "area_m2": m[f"area_{year}_m2"], "fold": fold, "n_obs_matched": nobs[year],
                                     "n_correct": nc, "n_wrong": 4 - nc})
                for j in range(4):
                    part[f"pred_{j + 1}"] = P[:, j]
                long_rows.append(part)
                yt, yp = np.repeat(y, 4), P.reshape(-1)
                summ.append({"region": reg_kr, "year": year, "seed": seed, "n_fields": len(y), "n_features": len(cols),
                             "accuracy": float((yt == yp).mean()), "macro_f1": float(f1_score(yt, yp, average="macro")),
                             **{f"frac_{c}of4": float((nc == c).mean()) for c in range(5)}})
                print(f"{reg_kr} {year} seed{seed}: acc={summ[-1]['accuracy']:.4f} f1={summ[-1]['macro_f1']:.4f} "
                      f"4/4={summ[-1]['frac_4of4']:.3f} (특징 {len(cols)}개)", flush=True)
                if seed == a.seeds[0]:   # 중요도: 전체 필지로 한 번 적합 (해석용)
                    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                                random_state=seed).fit(feats[year], y)
                    imps.append(pd.DataFrame({"region": reg_kr, "year": year, "feature": cols,
                                              "importance": rf.feature_importances_}))
    long = pd.concat(long_rows, ignore_index=True)
    long.to_csv(out / "per_field_long.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(imps).to_csv(out / "feature_importance.csv", index=False, encoding="utf-8-sig")
    wide = meta[["field_id", "region", "label_2025", "label_2026", "label_changed", "area_2025_m2", "area_2026_m2",
                 "flight_2025_db", "flight_2026_db", "updt_tp_2026", "chg_rsn_2026"]].copy()
    for year in (2025, 2026):
        pv = long[long["year"] == year].pivot_table(index=["field_id", "region"], columns="seed",
                                                    values="n_correct").reset_index()
        pv.columns = ["field_id", "region"] + [f"n_correct_{year}_seed{s}" for s in pv.columns[2:]]
        pv[f"n_correct_{year}_mean"] = pv[[c for c in pv.columns if c.startswith(f"n_correct_{year}_seed")]].mean(axis=1)
        wide = wide.merge(pv, on=["field_id", "region"], how="left")
    wide["delta_n_correct_mean"] = wide["n_correct_2026_mean"] - wide["n_correct_2025_mean"]
    wide.to_csv(out / "per_field_wide.csv", index=False, encoding="utf-8-sig")
    print("저장:", out)


if __name__ == "__main__":
    main()
