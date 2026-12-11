"""feature 행렬 로딩. scripts/ 의 XGBoost 비교 실험과 같은 정의를 그대로 재사용한다.

feature 이름 규칙
  대표값 :  NDVI_b05          (지수_구간번호)           -> stat = "대표값"
  분포   :  std_NDVI_b05 / q25_NDVI_b05 / q75_NDVI_b05 -> stat = "std" / "q25" / "q75"
구간 b00~b25 는 2025-10-01 부터 15일 간격 26개.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(PATHS.SENTINEL2_SCRIPTS))
import xgb_strategy_compare as base  # noqa: E402
import xgb_strategy_dist as dist_mod  # noqa: E402

warnings.filterwarnings("ignore")
OUTDIR = PATHS.S2_RESULTS_DIR
SRC_BASE = dist_mod.SRC_BASE
SRC_DIST = dist_mod.SRC_DIST
SET_OF = dist_mod.SET_OF
CROPS = base.CROPS
INDICES = base.INDICES


def load_matrix(strategy: str, with_dist: bool = False):
    """(X: DataFrame[필지 x feature], y: Series[작물], region: Series[지역]) 를 돌려준다.

    필지 집합은 10종 전략 비교 실험(xgb_strategy_all)과 같다 -> 점수를 서로 비교할 수 있다.
    with_dist=True 면 해당 전략의 픽셀 집합에서 계산한 std / q25 / q75 를 옆에 붙인다.
    """
    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *INDICES]
    srcs = list(SRC_BASE) + ([SRC_DIST] if with_dist else [])
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in srcs], ignore_index=True)
    for c in ["strategy", "crop", "field_id", "region"]:
        df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"])

    ref = OUTDIR / "xgb_strategy_all" / "predictions.csv"
    if ref.exists():
        ids = [str(i) for i in pd.read_csv(ref, index_col=0, encoding="utf-8-sig").index]
    else:
        ids = sorted(df.field_id.unique())
    meta = df.drop_duplicates("field_id").set_index("field_id")[["crop", "region"]].loc[ids]

    X = base.build_features(df, strategy).reindex(ids)
    if with_dist:
        X = pd.concat([X, dist_mod.dist_features(df, SET_OF[strategy]).reindex(ids)], axis=1)
    return X, meta["crop"], meta["region"]


def bin_start(b: int) -> pd.Timestamp:
    return pd.Timestamp(base.START) + pd.Timedelta(days=base.STEP * b)
