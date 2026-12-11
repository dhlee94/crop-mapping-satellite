"""팜맵 논/밭 리버스 5-fold (1개 fold 로 학습 -> 나머지 4개 fold 로 검증) : 2025 vs 2026.

- 지역(안성/해남)별, 연도(2025/2026)별로 따로 학습. 연도별 Sentinel-2 5~10월, 그 해 팜맵 라벨.
- fold 배정은 필지(UID) 단위, 시드별로 한 번만 만들어 두 연도에 똑같이 적용.
  (논/밭 2025 라벨 x 2026 라벨 조합 단위로 층화해서 두 해 모두 클래스 비율이 유지됨)
- 각 필지는 정확히 4번 검증된다 -> n_correct(0~4), n_wrong, pred_1..4
- 시드 3회(기본 0,1,2)

입력 : WORK/stats/<aoi 이름>/<aoi 이름>_stats_{10,20}m.csv , WORK/farmmap_fields_meta.csv
출력 : OUT/per_field_long.csv   (필지 x 연도 x 시드)
       OUT/per_field_wide.csv   (필지당 1행: 2025/2026 n_correct 시드별 + 평균, 면적, 라벨)
       OUT/summary.csv          (지역·연도·시드별 정확도 / macro-F1 / n_correct 분포)
       OUT/feature_matrix_<region>_<year>.csv
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

REGIONS = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}
B10 = ["B02", "B03", "B04", "B08", "ndvi"]
B20 = ["B05", "B06", "B07", "B8A", "B11", "B12"]
MONTHS = [5, 6, 7, 8, 9, 10]
MIN_VALID = 0.5          # 필지 내 유효(구름 제외) 면적 비율이 이 값 미만인 관측은 버린다


def load_stats(work, reg, year):
    name = f"aoi_{reg}_{year}"
    d = Path(work) / "stats" / name
    a = pd.read_csv(d / f"{name}_stats_10m.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    b = pd.read_csv(d / f"{name}_stats_20m.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    key = ["scene_id", "field_id"]
    b = b[key + [c for c in B20 if c in b.columns]]
    df = a[key + ["date", "valid_frac"] + B10].merge(b, on=key, how="left")
    df["date"] = pd.to_datetime(df["date"])
    return df


def build_features(df, fields):
    """필지 x (월 x 밴드) 월별 중앙값. 빈 월은 같은 필지 내 선형보간, 그래도 없으면 필지 전체 중앙값."""
    df = df[df["valid_frac"] >= MIN_VALID].copy()
    df["m"] = df["date"].dt.month
    bands = B10 + B20
    mon = df.groupby(["field_id", "m"])[bands].median()
    n_obs = df.groupby("field_id").size().reindex(fields).fillna(0).astype(int)
    full = mon.reindex(pd.MultiIndex.from_product([fields, MONTHS], names=["field_id", "m"]))
    full = full.groupby(level=0).transform(lambda s: s.interpolate(limit_direction="both"))
    full = full.fillna(full.median())
    X = full.unstack("m")
    X.columns = [f"{b}_m{m}" for b, m in X.columns]
    nd = full["ndvi"].unstack("m")
    X["ndvi_max"], X["ndvi_mean"], X["ndvi_std"] = nd.max(1), nd.mean(1), nd.std(1)
    X["n_obs"] = n_obs
    return X.loc[fields]


def assign_folds(strata, seed, k=5):
    """층별 셔플 후 라운드로빈 (오프셋 이어붙임) -> 소수 층도 k fold 에 고르게 분산."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(strata), dtype=int)
    off = 0
    for s in sorted(set(strata)):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        fold[idx] = (np.arange(len(idx)) + off) % k
        off += len(idx)
    return fold


def make_model(name, seed):
    """모델 팩토리. 모든 모델이 class_weight='balanced'. 선형 모델은 표준화 포함."""
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=seed))
    raise ValueError(f"unknown model: {name}")


def reverse_kfold(X, y, fold, seed, k=5, model="rf"):
    """fold f 로 학습 -> fold != f 전부 검증. 필지별 k-1개의 예측을 (필지, k-1) 로 반환."""
    preds = [[] for _ in range(len(y))]
    for f in range(k):
        tr = fold == f
        clf = make_model(model, seed)
        clf.fit(X[tr], y[tr])
        te = np.where(~tr)[0]
        for i, p in zip(te, clf.predict(X[te])):
            preds[i].append(p)
    return np.array(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(PATHS.FARMMAP_WORK))
    ap.add_argument("--out", default=str(PATHS.FARMMAP_OUT / "results"))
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
        feats = {}
        for year in (2025, 2026):
            X = build_features(load_stats(a.work, reg, year), fields)
            X.to_csv(out / f"feature_matrix_{reg}_{year}.csv", encoding="utf-8-sig")
            feats[year] = X.to_numpy(dtype=float)
        for seed in a.seeds:
            fold = assign_folds(strata, seed)
            for year in (2025, 2026):
                y = m[f"label_{year}"].to_numpy()
                P = reverse_kfold(feats[year], y, fold, seed)
                ok = (P == y[:, None])
                nc = ok.sum(1)
                part = pd.DataFrame({"field_id": fields, "region": reg_kr, "year": year, "seed": seed,
                                     "label": y, "area_m2": m[f"area_{year}_m2"], "fold": fold,
                                     "n_correct": nc, "n_wrong": 4 - nc})
                for j in range(4):
                    part[f"pred_{j + 1}"] = P[:, j]
                long_rows.append(part)
                yt, yp = np.repeat(y, 4), P.reshape(-1)
                dist = {f"frac_{c}of4": float((nc == c).mean()) for c in range(5)}
                summ.append({"region": reg_kr, "year": year, "seed": seed, "n_fields": len(y),
                             "accuracy": float((yt == yp).mean()),
                             "macro_f1": float(f1_score(yt, yp, average="macro")),
                             "baseline_major": float(pd.Series(y).value_counts(normalize=True).max()), **dist})
                print(f"{reg_kr} {year} seed{seed}: acc={summ[-1]['accuracy']:.4f} f1={summ[-1]['macro_f1']:.4f} "
                      f"4/4={dist['frac_4of4']:.3f} 0/4={dist['frac_0of4']:.3f}")

    long = pd.concat(long_rows, ignore_index=True)
    long.to_csv(out / "per_field_long.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    # 필지당 1행 (같이 분석하기 쉬운 형태)
    wide = meta[["field_id", "region", "label_2025", "label_2026", "label_changed", "area_2025_m2", "area_2026_m2",
                 "flight_2025_db", "flight_2026_db", "updt_tp_2026", "chg_rsn_2026"]].copy()
    for year in (2025, 2026):
        l = long[long["year"] == year]
        pv = l.pivot_table(index=["field_id", "region"], columns="seed", values="n_correct").reset_index()
        pv.columns = ["field_id", "region"] + [f"n_correct_{year}_seed{s}" for s in pv.columns[2:]]
        pv[f"n_correct_{year}_mean"] = pv[[c for c in pv.columns if c.startswith(f"n_correct_{year}_seed")]].mean(1)
        wide = wide.merge(pv, on=["field_id", "region"], how="left")
    wide["delta_n_correct_mean"] = wide["n_correct_2026_mean"] - wide["n_correct_2025_mean"]
    wide.to_csv(out / "per_field_wide.csv", index=False, encoding="utf-8-sig")
    print("저장:", out)


if __name__ == "__main__":
    main()
