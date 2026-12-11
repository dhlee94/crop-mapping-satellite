"""평가 공통: 필지 선택, 채점 기준, obs 구성, 분석기 생성.

정답(작물 라벨, year_season)은 채점에만 쓰고 모델 입력에는 넣지 않는다.
"""
from __future__ import annotations

import pandas as pd

from ..analyzer import LLMPhenologyAnalyzer
from ..data.fusion import build_fusion_obs
from ..data.s2 import DATA_DIR, field_crops, load_s2_obs

CROPS = ["콩", "벼", "마늘", "양파"]
# 가정: 라벨 작물별로 최성기가 들어가야 하는 구간 (year_season 이 '2026_하계' / '2025-2026' 등이라는 관찰에서 정한 것, 확정 아님)
WINDOW = {"콩": ("2026-06-01", "2026-10-31"), "벼": ("2026-06-01", "2026-10-31"),
          "마늘": ("2026-03-01", "2026-07-31"), "양파": ("2026-03-01", "2026-07-31"),
          "배추": ("2026-08-15", "2026-11-30")}  # 배추: year_season '2026_가을' 에서 정한 가정


def make_analyzer(spec: str, **kw) -> LLMPhenologyAnalyzer:
    """'anthropic:claude-sonnet-5-5' 형식의 spec 으로 분석기 생성."""
    provider, model = spec.split(":", 1)
    return LLMPhenologyAnalyzer(provider=provider, model=model, **kw)


def sensor_of(cfg: dict) -> str:
    return "fusion" if cfg["fusion"] else "s2"


def pick_cases(crops, indices, bands, per_crop: int = 1, min_obs: int = 30, seed: int = 0, region: str | None = None):
    """-> (cases[(작물, field_id)], s2 obs).
    per_crop=1: 작물별 Sentinel-2 유효 관측이 가장 많은 필지.
    per_crop>1: 관측 min_obs 회 이상인 필지 중 seed 고정 무작위 추출 (관측이 많은 필지만 고르는 편향을 줄임).
    region: 필지 ID 접두어로 지역 한정 (예: '전남_해남군')."""
    labels = field_crops()
    s2 = load_s2_obs(indices, bands)
    cnt = next(iter(s2.values())).groupby("field_id").size()
    cases = []
    for crop in crops:
        ids = labels[labels == crop].index.intersection(cnt.index)
        if region:
            ids = ids[ids.str.startswith(region + ":")]
        if per_crop == 1:
            cases.append((crop, cnt[ids].idxmax()))
            continue
        pool = cnt[ids][cnt[ids] >= min_obs]
        print(f"  {crop}: 후보 필지 {len(ids)}개 중 관측 {min_obs}회 이상 {len(pool)}개")
        for fid in pool.sample(min(per_crop, len(pool)), random_state=seed).index:
            cases.append((crop, fid))
    return cases, s2


def build_obs(cfg: dict, s2: dict | None = None) -> dict:
    """cfg(indices, bands, fusion, daily, cases) -> obs. fusion 이면 PlanetScope+Sentinel-2, 아니면 Sentinel-2."""
    if cfg["fusion"]:
        return build_fusion_obs({c["field"]: c["truth"] for c in cfg["cases"]}, cfg["indices"], cfg["indices"],
                                cfg["bands"], daily=cfg["daily"])
    return s2 if s2 is not None else load_s2_obs(cfg["indices"], cfg["bands"], fields=[c["field"] for c in cfg["cases"]])


def year_seasons() -> pd.Series:
    """field_id -> year_season 라벨 (참고용, 모델 입력에 쓰지 않음)."""
    df = pd.read_csv(DATA_DIR / "all_stats_10m.csv", encoding="utf-8-sig", usecols=["field_id", "region", "year_season"])
    df["fid"] = df["region"].str.replace(" ", "_") + ":" + df["field_id"]
    return df.drop_duplicates("fid").set_index("fid")["year_season"]


def score(truth: str, seasons: list[dict], crops) -> tuple[bool, bool, str | None]:
    """-> (window_correct, any_season, 창에 든 시즌의 예측).
    window_correct: 라벨 작물의 WINDOW 구간에 최성기(mos)가 드는 시즌의 예측이 라벨과 같은가.
    any_season    : 어느 시즌이든 예측 작물 중 라벨이 있는가 (느슨한 기준)."""
    lo, hi = (pd.Timestamp(x) for x in WINDOW[truth])
    pred_in = None
    for s, c in zip(seasons, crops):
        if s.get("mos") and lo <= pd.Timestamp(s["mos"]) <= hi:
            pred_in = c.crop
            break
    return pred_in == truth, truth in [c.crop for c in crops], pred_in
