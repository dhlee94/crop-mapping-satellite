"""통합형 모델 비교 평가 (PlanetScope 입력, 호출 수 = 모델 수 x 필지 수).

정답 기준 (둘 다 '정답'이 아니라 참고 기준):
  - 작물: 필지가 속한 데이터 폴더의 작물 (regions_<작물>)
  - 날짜: 기존 알고리즘(cropphen.run_fields) 결과 — 콩 프리셋만 있어 콩 필지에만 비교
"""
from __future__ import annotations

import time

import pandas as pd

from ..analyzer import LLMPhenologyAnalyzer
from .common import CROPS

DEFAULT_MODELS = ["anthropic:claude-haiku-5-5", "anthropic:claude-sonnet-5-5",
                  "gemini:gemini-2.5-flash", "gemini:gemini-2.5-pro"]
YEAR = 2026


def _days(a, b):
    try:
        return abs((pd.Timestamp(a) - pd.Timestamp(b)).days)
    except Exception:
        return None


def run_eval(models=None, crops=None, extra=(), year: int = YEAR) -> pd.DataFrame:
    """작물별 해당 연도 관측이 가장 많은 필지 1개 x 모델. extra: 입력에 열로 추가할 지수 (예: ['ndvi', 'pri'])."""
    from cropphen import load_csv, load_obs, run_fields, scale_to_ndvi
    from cropphen.loader import default_csv

    cases = []
    for crop in crops or CROPS:
        obs = load_obs("ps", data_crop=crop)
        s = obs["sos"]
        fid = s[s["date"].dt.year == year].groupby("field_id").size().idxmax()
        for idx in extra:  # ndvi/ndre/msavi 는 NDVI 범위로 보정, 그 밖(pri 등)은 원시값
            raw = load_csv(default_csv(crop), idx)
            obs[idx] = scale_to_ndvi(raw, idx) if idx in ("ndvi", "ndre", "msavi") else raw
        ref = None
        if crop == "콩":
            base = {k: obs[k] for k in ("sos", "peak", "eos")}  # 기존 알고리즘은 원래 3개 지수만
            df, _ = run_fields({k: v[v["field_id"] == fid] for k, v in base.items()}, year)
            ref = df.iloc[0]
        cases.append((crop, fid, obs, ref))

    rows = []
    for spec in models or DEFAULT_MODELS:
        provider, model = spec.split(":", 1)
        try:
            an = LLMPhenologyAnalyzer(provider=provider, model=model)
        except Exception as e:
            print(f"[skip] {spec}: {e}")
            continue
        for crop, fid, obs, ref in cases:
            t0 = time.time()
            try:
                r = an.analyze(obs, fid, year)
            except Exception as e:
                rows.append(dict(model=spec, truth=crop, error=str(e)[:80]))
                print(f"[fail] {spec} {crop}: {str(e)[:120]}")
                continue
            top, p = r.crop_classification.candidates[0], r.phenology
            row = dict(model=spec, truth=crop, pred=top.crop_name, prob=top.probability, correct=top.crop_name == crop,
                       sos=p.sos, mos=p.mos, eos=p.eos, sec=round(time.time() - t0, 1))
            if ref is not None:
                row.update(d_sos=_days(p.sos, ref["SOS"]), d_mos=_days(p.mos, ref["Peak"]), d_eos=_days(p.eos, ref["EOS"]))
            rows.append(row)
            print(f"{spec:32s} {crop}: {top.crop_name}({top.probability}%) {p.sos} {p.mos} {p.eos} {row['sec']}s")
        print("[합계]", an.usage_summary())
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """모델별 작물 정답 수 / 평균 소요 / 날짜 오차(콩 필지, 기존 알고리즘 대비)."""
    return df.groupby("model").agg(작물정답=("correct", "sum"), 시도=("truth", "size"), 평균초=("sec", "mean"),
                                   오차_sos=("d_sos", "mean"), 오차_mos=("d_mos", "mean"), 오차_eos=("d_eos", "mean")).round(1)
