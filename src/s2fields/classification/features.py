"""필지 통계(data_stats) -> 분류용 feature 행렬.

필지(field) 단위로 시계열을 15일 간격으로 리샘플해 (필지 x [밴드_구간]) 행렬을 만든다.
경로는 환경변수로 바꿀 수 있다: S2_DATA_DIR (기본 data/interim/sentinel2/data_stats), S2_OUT_DIR (기본 outputs/sentinel2).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import os
from pathlib import Path

import pandas as pd

DATA = PATHS.S2_DATA_STATS
OUT = PATHS.S2_RESULTS_DIR


def setup_plot() -> None:
    """그래프 스크립트용 준비: 출력 폴더 생성, 비대화형 백엔드, 한글 폰트."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False

# 철원군만 median/std/p25/p75 컬럼이 있어서, 모든 지역에 공통인 '평균' 밴드값만 사용
BANDS = {"10m": ["B02", "B03", "B04", "B08", "ndvi"],
         "20m": ["B05", "B06", "B07", "B8A", "B11", "B12"]}
KEY = ["scene_id", "date", "field_id", "region", "crop"]
START, END, STEP = "2026-04-15", "2026-10-31", 15   # 생육기간, 15일 bin
MIN_VALID = 0.5                                     # 구름 등으로 유효 픽셀 비율이 낮은 관측 제외
SEED = 42


def load_all() -> pd.DataFrame:
    """지역 폴더별 10m + 20m *_median 컬럼 + ndvi를 scene 단위로 병합."""
    frames = []
    for d in sorted(DATA.iterdir()):
        if not d.is_dir():
            continue
        r = {}
        for res in ("10m", "20m"):
            f = next(d.glob(f"*_stats_{res}.csv"))
            df = pd.read_csv(f, encoding="utf-8-sig")
            keep = KEY + [c for c in df.columns if c in BANDS[res]] + ["valid_frac"]
            r[res] = df[keep].rename(columns={"valid_frac": f"vf_{res}"})
        m = r["10m"].merge(r["20m"].drop(columns=["date", "region", "crop"]),
                           on=["scene_id", "field_id"], how="inner")
        frames.append(m)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df[(df.vf_10m >= MIN_VALID) & (df.vf_20m >= MIN_VALID)].dropna()
    df = df[(df.date >= START) & (df.date <= END)]
    return df.drop(columns=["vf_10m", "vf_20m", "scene_id"])


def build_features(df: pd.DataFrame):
    """필지별 시계열 -> 15일 bin 평균 -> 선형보간 -> (필지 x [밴드_bin]) 행렬."""
    bands = [c for c in df.columns if c not in ("date", "field_id", "region", "crop")]
    edges = pd.date_range(START, END, freq=f"{STEP}D")
    centers = edges[:-1] + pd.Timedelta(days=STEP / 2)
    rows, meta = [], []
    for fid, g in df.groupby("field_id"):
        b = pd.cut(g.date, edges, labels=False)
        agg = g.groupby(b)[bands].mean().reindex(range(len(centers)))
        if agg.notna().all(axis=1).sum() < 3:      # 관측이 너무 적은 필지 제외
            continue
        agg.index = centers
        agg = agg.interpolate(limit_direction="both")
        flat = {f"{c}_{i.strftime('%m%d')}": v for i, row in agg.iterrows() for c, v in row.items()}
        rows.append(flat)
        meta.append((fid, g.region.iloc[0], g.crop.iloc[0]))
    X = pd.DataFrame(rows)
    meta = pd.DataFrame(meta, columns=["field_id", "region", "crop"])
    return X, meta
