"""관측 조건을 맞춘 리버스 5-fold: 2025 vs 2026.

필지 x 월 단위로 두 해의 유효 관측(valid_frac >= MIN_VALID) 수를 min(2025, 2026) 으로 맞춘다
(많은 쪽에서 무작위로 덜어냄, 한쪽이 0 이면 두 해 모두 그 달을 비움).
-> 필지당 관측 수와 결측 월 패턴이 두 해에서 동일. 서브샘플은 시드마다 다르게 뽑는다.
나머지 절차(특징, fold 배정, RF, 리버스 5-fold)는 reverse_kfold.py 와 완전히 같다.

출력(OUT, 기본 results_matched): per_field_long.csv, per_field_wide.csv, summary.csv, feature_matrix_*.csv(시드0)
이후 pca_plot.py --res <OUT> 로 PCA 분리도도 같은 조건으로 볼 수 있다.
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
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
from reverse_kfold import (MIN_VALID, REGIONS, assign_folds, build_features,  # noqa: E402
                           load_stats, reverse_kfold)


def match_obs(d25, d26, seed):
    """두 해의 (field, month) 별 관측 수를 min 으로 맞춰 서브샘플한 (d25, d26) 반환."""
    ds = []
    for d in (d25, d26):
        d = d[d["valid_frac"] >= MIN_VALID].copy()
        d["m"] = d["date"].dt.month
        ds.append(d)
    k = [d.groupby(["field_id", "m"]).size() for d in ds]
    kmin = pd.concat(k, axis=1, keys=["a", "b"]).fillna(0).min(axis=1).astype(int)
    out = []
    for j, d in enumerate(ds):
        rng = np.random.default_rng(seed * 10 + j)
        d["_r"] = rng.random(len(d))
        d["_rank"] = d.groupby(["field_id", "m"])["_r"].rank(method="first")
        key = pd.MultiIndex.from_frame(d[["field_id", "m"]])
        d["_k"] = kmin.reindex(key).fillna(0).to_numpy()
        out.append(d[d["_rank"] <= d["_k"]].drop(columns=["_r", "_rank", "_k"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(PATHS.FARMMAP_WORK))
    ap.add_argument("--out", default=str(PATHS.FARMMAP_OUT / "results_matched"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(Path(a.work) / "farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")

    long_rows, summ = [], []
    for reg, reg_kr in REGIONS.items():
        m = meta[meta["region"] == reg_kr].sort_values("field_id").reset_index(drop=True)
        fields = m["field_id"].tolist()
        strata = (m["label_2025"] + m["label_2026"]).to_numpy()
        raw = {y: load_stats(a.work, reg, y) for y in (2025, 2026)}
        for seed in a.seeds:
            d25, d26 = match_obs(raw[2025], raw[2026], seed)
            feats, nobs = {}, {}
            for year, d in ((2025, d25), (2026, d26)):
                X = build_features(d, fields)
                nobs[year] = X["n_obs"].to_numpy()
                if seed == a.seeds[0]:
                    X.to_csv(out / f"feature_matrix_{reg}_{year}.csv", encoding="utf-8-sig")
                feats[year] = X.to_numpy(dtype=float)
            assert (nobs[2025] == nobs[2026]).all(), "관측 수가 두 해에서 달라선 안 됨"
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
                summ.append({"region": reg_kr, "year": year, "seed": seed, "n_fields": len(y),
                             "n_obs_median": float(np.median(nobs[year])),
                             "accuracy": float((yt == yp).mean()), "macro_f1": float(f1_score(yt, yp, average="macro")),
                             **{f"frac_{c}of4": float((nc == c).mean()) for c in range(5)}})
                print(f"{reg_kr} {year} seed{seed}: acc={summ[-1]['accuracy']:.4f} f1={summ[-1]['macro_f1']:.4f} "
                      f"n_obs중앙={summ[-1]['n_obs_median']:.0f} 4/4={summ[-1]['frac_4of4']:.3f}", flush=True)

    long = pd.concat(long_rows, ignore_index=True)
    long.to_csv(out / "per_field_long.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    wide = meta[["field_id", "region", "label_2025", "label_2026", "label_changed", "area_2025_m2", "area_2026_m2",
                 "flight_2025_db", "flight_2026_db", "updt_tp_2026", "chg_rsn_2026"]].copy()
    for year in (2025, 2026):
        pv = long[long["year"] == year].pivot_table(index=["field_id", "region"], columns="seed",
                                                    values="n_correct").reset_index()
        pv.columns = ["field_id", "region"] + [f"n_correct_{year}_seed{s}" for s in pv.columns[2:]]
        sc = [c for c in pv.columns if c.startswith(f"n_correct_{year}_seed")]
        pv[f"n_correct_{year}_mean"] = pv[sc].mean(axis=1)
        wide = wide.merge(pv, on=["field_id", "region"], how="left")
    wide = wide.merge(long[(long.year == 2025) & (long.seed == a.seeds[0])][["field_id", "region", "n_obs_matched"]],
                      on=["field_id", "region"], how="left")
    wide["delta_n_correct_mean"] = wide["n_correct_2026_mean"] - wide["n_correct_2025_mean"]
    wide.to_csv(out / "per_field_wide.csv", index=False, encoding="utf-8-sig")
    print("저장:", out)


if __name__ == "__main__":
    main()
