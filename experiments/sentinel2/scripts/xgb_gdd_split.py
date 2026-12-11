"""정해진 지역 분할(학습 지역 -> 평가 지역)에서 시간축 비교: 달력 15일 vs 공통 GDD.

기본 설정 = 서남해안 그룹 안에서
  학습: 해남, 무안, 고창          평가: 군산, 화순, 나주, 장흥, 당진
  (--swap 이면 방향을 뒤집어: 학습 = 화순·나주·장흥·군산·당진, 평가 = 해남·무안·고창)
같은 필지, 같은 학습/평가 분할, 같은 모델, 같은 시드 -> 시간축만 다르다.
평가 지표는 평가 지역에 실제로 있는 작물(벼·콩)만으로 계산한다 (macro-F1 도 벼·콩 평균).
GDD 구간 수는 이 그룹 지역들의 GDD 범위로 정한다.

실행: python experiments/sentinel2/scripts/xgb_gdd_split.py [--swap] [--seeds 5]
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_gdd_axis as ax  # noqa: E402
base = ax.base

warnings.filterwarnings("ignore")
TRAIN = ["전남 해남군", "전남 무안군", "전북 고창군"]
TEST = ["전북 군산시", "전남 화순군", "전남 나주시", "전남 장흥군", "충남 당진시"]
EVAL_CROPS = ["벼", "콩"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--strategy", default="area")
    a = ap.parse_args()
    train_r, test_r = (TEST, TRAIN) if a.swap else (TRAIN, TEST)
    regions = TRAIN + TEST

    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.read_parquet(base.SRC, columns=cols)
    for c in ["strategy", "crop", "field_id", "region"]:
        df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df.region.isin(regions)]
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]]

    feats = {"calendar": base.build_features(df, a.strategy)}
    for name, spec in ax.VARIANTS.items():
        if spec:
            feats[name] = ax.build_gdd_features(df, a.strategy, *spec, regions=regions)
    ids = sorted(set.intersection(*[set(f.index) for f in feats.values()]))
    meta = meta.loc[ids]
    tr = np.array([r in train_r for r in meta.region])
    te = np.array([r in test_r for r in meta.region])
    y = meta.crop.to_numpy()
    print(f"학습 지역 {train_r}\n평가 지역 {test_r}")
    print(f"학습 {tr.sum()}개 {pd.Series(y[tr]).value_counts().to_dict()} | 평가 {te.sum()}개 {pd.Series(y[te]).value_counts().to_dict()}", flush=True)
    for n, f in feats.items():
        print(f"  {n:9s} feature {f.shape[1]}개 | 결측률 {f.loc[ids].isna().mean().mean():.1%}", flush=True)

    rows, cms = [], {}
    for n, f in feats.items():
        X = f.loc[ids].to_numpy()
        for seed in range(a.seeds):
            p = base.XGB(200, seed=seed).fit(X[tr], y[tr]).predict(X[te])
            yt = y[te]
            f1 = f1_score(yt, p, labels=EVAL_CROPS, average=None, zero_division=0)
            rows.append(dict(time_axis=n, seed=seed, accuracy=accuracy_score(yt, p), macro_F1_2crop=f1.mean(), F1_벼=f1[0], F1_콩=f1[1]))
            cms.setdefault(n, []).append(confusion_matrix(yt, p, labels=EVAL_CROPS + ["배추", "마늘"]))
    r = pd.DataFrame(rows)
    out = PATHS.S2_RESULTS_DIR / "xgb_gdd_split"
    out.mkdir(parents=True, exist_ok=True)
    tag = "swap" if a.swap else "default"
    r.to_csv(out / f"results_{tag}.csv", index=False, encoding="utf-8-sig")
    g = r.groupby("time_axis")[["accuracy", "macro_F1_2crop", "F1_벼", "F1_콩"]].agg(["mean", "std"]).round(4)
    pd.set_option("display.width", 220)
    print("\n== 평가 지역 점수 (시드 평균 ± sd) ==")
    print(g.loc[list(feats)].to_string())
    print("\n== 혼동행렬(시드 합, 행=실제 벼·콩, 열=예측 벼·콩·배추·마늘) ==")
    for n in feats:
        print(n, np.sum(cms[n], axis=0)[:2].tolist())
    p = r.pivot(index="seed", columns="time_axis", values="accuracy")
    print("\n시드별 정확도 차이 (GDD - 달력): gdd10", (p.gdd10 - p.calendar).round(3).tolist(), "| gdd5", (p.gdd5 - p.calendar).round(3).tolist())


if __name__ == "__main__":
    main()
