"""Sentinel-2(또는 PlanetScope+Sentinel-2 융합) 입력으로 통합형 모델 평가.

작물당 유효 관측이 가장 많은 필지 1개 x 모델 수 만큼 호출한다 (기본 모델: Sonnet 5.5 하나).
작물 정답은 필지 데이터의 crop 라벨(채점 전용). 주 시즌 정답(correct)과 어느 시즌이든 포함(any_season)을 센다.
"""
from __future__ import annotations

import time

import pandas as pd

from ..analyzer import LLMPhenologyAnalyzer
from .common import CROPS, build_obs, pick_cases


def run_eval_s2(indices=(), bands=(), models=("anthropic:claude-sonnet-5-5",), crops=None, fusion: bool = False,
                daily: bool = False, use_region: bool = True, dry_run: bool = False) -> pd.DataFrame | None:
    indices, bands = list(indices), list(bands)
    if not (indices or bands):
        raise ValueError("indices 또는 bands 가 필요합니다")
    cases, s2 = pick_cases(crops or CROPS, indices, bands)
    obs = build_obs(dict(indices=indices, bands=bands, fusion=fusion, daily=daily,
                         cases=[dict(truth=c, field=f) for c, f in cases]), s2)
    print("필지:", cases)

    if dry_run:
        an = LLMPhenologyAnalyzer.__new__(LLMPhenologyAnalyzer)
        an.use_region = use_region
        p = an.build_prompt(obs, cases[0][1], None)
        print(p[:600], "\n...\n프롬프트 길이(글자):", len(p), " 줄 수:", p.count("\n"))
        return None

    rows = []
    for spec in models:
        provider, model = spec.split(":", 1)
        an = LLMPhenologyAnalyzer(provider=provider, model=model, sensor="fusion" if fusion else "s2", use_region=use_region)
        for crop, fid in cases:
            t0 = time.time()
            try:
                r = an.analyze(obs, fid, None)
            except Exception as e:
                rows.append(dict(model=spec, truth=crop, field=fid, error=str(e)[:80]))
                print("[fail]", crop, str(e)[:120])
                continue
            top, p = r.crop_classification.candidates[0], r.phenology
            extra = [x.crop_name for x in r.additional_seasons]
            rows.append(dict(model=spec, truth=crop, field=fid, pred=top.crop_name, prob=top.probability,
                             correct=top.crop_name == crop, any_season=(top.crop_name == crop) or (crop in extra),
                             extra="|".join(f"{x.crop_name}:{x.sos}~{x.eos}" for x in r.additional_seasons),
                             sos=p.sos, mos=p.mos, eos=p.eos, sec=round(time.time() - t0, 1)))
            print(f"{spec:30s} {crop}: 주={top.crop_name}({top.probability}%) {p.sos}~{p.eos} / "
                  f"추가시즌: {[(x.crop_name, x.sos, x.eos) for x in r.additional_seasons]}")
        print("[합계]", an.usage_summary())
    df = pd.DataFrame(rows)
    if "correct" in df:
        print("\n주 시즌 정답", int(df["correct"].sum()), "/", len(df),
              "| 어느 시즌이든 정답 포함", int(df["any_season"].sum()), "/", len(df))
    return df
