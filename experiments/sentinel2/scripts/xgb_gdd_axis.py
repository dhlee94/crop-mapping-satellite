"""시간축 비교: 달력 15일 구간(기준) vs 공통 GDD 구간.

모든 필지에 '같은' GDD 정의를 준다 (작물별 기준온도/기산일 없음).
  GDD_cum(region, date) = 2025-10-01(위성 데이터 시작)부터 이어서 누적한 일 GDD
  일 GDD = max((Tmax+Tmin)/2 - Tbase, 0),  지역 = 필지가 속한 시군의 가장 가까운 AWS 관측소 (src/kma_weather 참고)
  구간 = 누적 GDD 를 같은 폭 W 로 자른 칸. 구간 수는 달력 기준(26)과 비슷하게 맞춘다.
변형: calendar(기준) / gdd10 (Tbase 10°C, W=110) / gdd5 (Tbase 5°C, W=160)
같은 필지·같은 분할·같은 시드·같은 모델·같은 전략(area) -> 시간축만 다르다.

입력 : data/interim/sentinel2/pixelmatch/pixelmatch_s2.parquet,  outputs/kma/gdd_daily_cum.parquet
출력 : outputs/sentinel2/xgb_gdd_axis/results_all_runs.csv, results_summary.csv
실행 : python experiments/sentinel2/scripts/xgb_gdd_axis.py [--region] [--strategy area]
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

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_strategy_compare as base  # noqa: E402  (XGB, build_features, metrics, 상수)

warnings.filterwarnings("ignore")
GDD_FILE = PATHS.KMA_GDD_FILE
OUT = PATHS.S2_RESULTS_DIR / "xgb_gdd_axis"
T0 = pd.Timestamp(base.START)
VARIANTS = {"calendar": None, "gdd10": (10, 110.0), "gdd5": (5, 160.0)}


def gdd_cum_table(tbase: int) -> pd.DataFrame:
    """index=date, columns=region. 2025-10-01 부터 이어서 누적."""
    cum = pd.read_parquet(GDD_FILE)
    cols = [c for c in cum.columns if c.endswith(f"|{tbase}")]
    cum = cum[cols]
    cum.columns = [c.split("|")[0] for c in cols]
    daily = cum.groupby(cum.index.year).diff().fillna(cum)        # 연 단위로 리셋된 누적 -> 일 GDD
    return daily[daily.index >= T0].cumsum()


def build_gdd_features(df: pd.DataFrame, strategy: str, tbase: int, width: float, regions=None) -> pd.DataFrame:
    d = df[(df.strategy == strategy) & (df.valid_frac >= base.MIN_VALID)].copy()
    tab = gdd_cum_table(tbase)
    if regions is not None:
        tab = tab[list(regions)]                      # 구간 수는 이 지역들의 GDD 범위로 정한다
    long = tab.stack().rename("gdd").reset_index()
    long.columns = ["date", "region", "gdd"]
    d = d.merge(long, on=["region", "date"], how="inner")
    nb = int(np.ceil(tab.max().max() / width))
    d["bin"] = np.floor(d["gdd"] / width).astype(int).clip(upper=nb - 1)
    g = d.groupby(["field_id", "bin"])[base.INDICES].mean()
    wide = g.unstack("bin").reindex(columns=pd.MultiIndex.from_product([base.INDICES, range(nb)]))
    wide.columns = [f"{i}_g{b:02d}" for i, b in wide.columns]
    return wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", action="store_true", help="지역 단위 검증(leave-one-region-out)도 실행")
    ap.add_argument("--strategy", default="area")
    ap.add_argument("--n-estimators", type=int, default=200)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.read_parquet(base.SRC, columns=cols)
    for c in ["strategy", "crop", "field_id", "region"]:
        df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]]

    feats = {"calendar": base.build_features(df, a.strategy)}
    for name, spec in VARIANTS.items():
        if spec:
            feats[name] = build_gdd_features(df, a.strategy, *spec)
    ids = sorted(set.intersection(*[set(f.index) for f in feats.values()]))
    meta = meta.loc[ids]
    y, grp = meta["crop"], meta["region"]
    print(f"필지 {len(ids)}개 | 작물 {y.value_counts().to_dict()}", flush=True)
    for n, f in feats.items():
        print(f"  {n:9s} feature {f.shape[1]:3d}개 | 결측률 {f.loc[ids].isna().mean().mean():.1%}", flush=True)

    rows = []
    for seed in base.SEEDS:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(ids, y))
        for n, f in feats.items():
            X = f.loc[ids].to_numpy()
            pred = np.empty(len(ids), dtype=object)
            t0 = time.time()
            for tr, te in folds:
                pred[te] = base.XGB(a.n_estimators, seed=seed).fit(X[tr], y.iloc[tr]).predict(X[te])
            m = base.metrics(y, pred)
            rows.append(dict(cv="random5fold", seed=seed, axis=n, **m))
            print(f"[5-fold seed{seed}] {n:9s} acc {m['accuracy']:.4f} macroF1 {m['macro_F1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results_all_runs.csv", index=False, encoding="utf-8-sig")

    if a.region:
        logo = list(LeaveOneGroupOut().split(ids, y, grp))
        for n, f in feats.items():
            X = f.loc[ids].to_numpy()
            pred = np.empty(len(ids), dtype=object)
            t0 = time.time()
            for tr, te in logo:
                pred[te] = base.XGB(a.n_estimators, seed=0).fit(X[tr], y.iloc[tr]).predict(X[te])
            m = base.metrics(y, pred)
            rows.append(dict(cv="leave_one_region_out", seed=0, axis=n, **m))
            print(f"[region-CV] {n:9s} acc {m['accuracy']:.4f} macroF1 {m['macro_F1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "results_all_runs.csv", index=False, encoding="utf-8-sig")

    r = pd.DataFrame(rows)
    summ = r.groupby(["cv", "axis"]).agg(accuracy=("accuracy", "mean"), acc_sd=("accuracy", "std"), macro_F1=("macro_F1", "mean"),
                                         **{c: (c, "mean") for c in [f"F1_{c}" for c in base.CROPS]}).round(4)
    summ.to_csv(OUT / "results_summary.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(summ.to_string())


if __name__ == "__main__":
    main()
