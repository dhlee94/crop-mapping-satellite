"""2단계 파이프라인 평가 (시즌 추출 -> 작물 분류).

  result = extract_seasons(indices=["ndvi", "ndre", "msavi"], crops=["콩", "벼"], region="전남_해남군",
                           per_crop=5, out="results/stage1_x.json")          # 1단계: 중간 모델, 필지당 1회 호출
  df = classify_seasons("results/stage1_x.json", variants=["B", "D"], model="anthropic:claude-haiku-5-5")   # 2단계

1단계 결과를 저장해 두면 2단계는 모델/입력 변형(A,B,C,D)을 바꿔 1단계 비용 없이 반복할 수 있다.
채점은 cropllm.evaluation.common.score 참고 (정답 라벨은 채점에만 사용, 모델 입력에는 넣지 않음).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .. import features
from ..pipeline import run_stage1, run_stage2
from ..prompts import stage1_prompt, stage2_prompt
from .common import CROPS, build_obs, make_analyzer, pick_cases, score, sensor_of, year_seasons


def extract_seasons(indices=(), bands=(), crops=None, per_crop: int = 1, region: str | None = None, min_obs: int = 30,
                    seed: int = 0, fusion: bool = False, daily: bool = False, use_region: bool = True,
                    model: str = "anthropic:claude-sonnet-5-5", dry_run: bool = False, out: str | Path | None = None,
                    style: str = "full", effort: str | None = None, obs_flag: bool = False) -> dict | None:
    """1단계: 필지별 시즌 목록 추출. -> {config, stage1_model, style, results{field_id: {truth, seasons, tokens, ...}}} (out 이 있으면 JSON 저장).
    style: full(기존) / short(서술 길이 제한) / min(날짜만), effort: low|medium|high|... (사고 토큰량) — 출력 토큰을 줄였을 때의 성능 비교용 (compare_stage1)."""
    indices, bands = list(indices), list(bands)
    if not (indices or bands):
        raise ValueError("indices 또는 bands 가 필요합니다")
    cases, s2 = pick_cases(crops or CROPS, indices, bands, per_crop, min_obs, seed, region)
    cfg = dict(indices=indices, bands=bands, fusion=fusion, daily=daily, use_region=use_region, obs_flag=obs_flag,
               cases=[dict(truth=c, field=f) for c, f in cases])
    obs = build_obs(cfg, s2)
    print("필지:", cases)
    if dry_run:
        p = stage1_prompt(obs, cases[0][1], use_region, obs_flag)
        print(p[:500], "\n...\n1단계 프롬프트 길이(글자):", len(p))
        return None

    an = make_analyzer(model, effort=effort)
    ys = year_seasons()
    result = dict(config=cfg, stage1_model=model, style=style, effort=effort, results={})
    for crop, fid in cases:
        t0 = time.time()
        try:
            r = run_stage1(an, obs, fid, sensor_of(cfg), use_region, style, obs_flag)
        except Exception as e:
            print("[fail]", crop, str(e)[:120])
            continue
        result["results"][fid] = dict(truth=crop, year_season=ys.get(fid), seasons=[s.model_dump() for s in r.seasons],
                                      reasoning=getattr(r, "reasoning", ""), tokens=dict(an.last_usage),
                                      sec=round(time.time() - t0, 1))
        print(f"{crop} {fid}: 시즌 {len(r.seasons)}개", [(s.sos, s.mos, s.eos) for s in r.seasons])
    print("[합계]", an.usage_summary())
    if out:
        Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print("saved", out)
    return result


def classify_seasons(stage1: str | Path | dict, variants=("B",), model: str = "anthropic:claude-haiku-5-5",
                     dry_run: bool = False, out: str | Path | None = None, effort: str | None = None) -> pd.DataFrame | None:
    """2단계: 저장된 1단계 결과로 작물 분류. variants: A 날짜+지역 / B +전체 시계열 / C +요약값 / D +여름 곡선 지표.
    -> 행 = (변형, 필지) DataFrame (window_correct, any_season, pred_in_window, per_season ...)."""
    data = stage1 if isinstance(stage1, dict) else json.loads(Path(stage1).read_text(encoding="utf-8"))
    cfg, res = data["config"], data["results"]
    variants = list(variants)
    obs = build_obs(cfg)
    sensor = sensor_of(cfg)
    flag = cfg.get("obs_flag", False)
    fobs = ref = None
    if "D" in variants:
        if cfg["fusion"]:
            raise ValueError("변형 D 는 Sentinel-2 단독 입력에서만 지원합니다")
        fobs, ref = features.load_feature_obs([c["field"] for c in cfg["cases"]]), features.get_reference()
        leak = [r for r in features.REF_REGIONS if any(c["field"].startswith(r + ":") for c in cfg["cases"])]
        if leak:
            print(f"[주의] 평가 필지가 기준값 계산 지역({leak})과 겹침 -> 콩/벼 점수에 누수가 있을 수 있음")

    def extra_text(fid, v):
        return features.features_text(fobs, fid, ref) if v == "D" else ""

    if dry_run:
        fid = next(iter(res))
        for v in variants:
            p = stage2_prompt(obs, fid, res[fid]["seasons"], v, sensor, cfg["use_region"], extra_text(fid, v), flag)
            print(f"변형 {v}: 프롬프트 길이(글자) {len(p)}")
        v = variants[-1]
        print(f"\n--- 변형 {v} 예시 (끝부분) ---\n"
              + stage2_prompt(obs, fid, res[fid]["seasons"], v, sensor, cfg["use_region"], extra_text(fid, v), flag)[-1400:])
        return None

    an = make_analyzer(model, effort=effort)
    rows = []
    for v in variants:
        for fid, r in res.items():
            try:
                o = run_stage2(an, obs, fid, r["seasons"], v, sensor, cfg["use_region"], extra_text(fid, v), flag)
            except Exception as e:
                rows.append(dict(model=model, variant=v, truth=r["truth"], field=fid, error=str(e)[:80]))
                print("[fail]", v, r["truth"], str(e)[:120])
                continue
            by_no = {c.season_no: c for c in o.crops}
            crops = [by_no.get(i + 1) or o.crops[min(i, len(o.crops) - 1)] for i in range(len(r["seasons"]))] if o.crops else []
            ok, anyok, pred_in = score(r["truth"], r["seasons"], crops) if crops else (False, False, None)
            rows.append(dict(model=model, variant=v, truth=r["truth"], year_season=r["year_season"], field=fid,
                             window_correct=ok, any_season=anyok, pred_in_window=pred_in,
                             per_season="|".join(f"{c.crop}({c.probability:.0f})" for c in crops)))
            print(f"[{v}] {r['truth']:3s} 창내예측={pred_in} 시즌별={[c.crop for c in crops]}")
    print("[합계]", an.usage_summary())
    df = pd.DataFrame(rows)
    if out:
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print("saved", out)
    return df


def compare_stage1(paths: dict[str, str | Path], base: str | None = None, match_days: int = 30) -> pd.DataFrame:
    """여러 1단계 결과(예: style 별)를 비교. paths = {이름: JSON 경로}. 기준(base, 기본 첫 항목)과 같은 필지만 비교한다.
    열: 호출 수, 필지당 평균 출력 토큰, 시즌 수 평균, 기준과 시즌 수가 같은 필지 비율,
        기준 시즌과 짝지어진 비율(mos 가 match_days 이내로 가장 가까운 시즌)과 그 짝의 평균 날짜 차이(sos/mos/eos, 일)."""
    data = {k: json.loads(Path(p).read_text(encoding="utf-8")) for k, p in paths.items()}
    base = base or next(iter(data))
    ref = data[base]["results"]
    rows = []
    for name, d in data.items():
        res = d["results"]
        common = [f for f in res if f in ref]
        n_eq, matched, total_ref, diffs = 0, 0, 0, {"sos": [], "mos": [], "eos": []}
        for f in common:
            a, b = ref[f]["seasons"], res[f]["seasons"]
            n_eq += len(a) == len(b)
            total_ref += len(a)
            used = set()
            for sa in a:
                if not sa.get("mos"):
                    continue
                cand = [(abs((pd.Timestamp(sb["mos"]) - pd.Timestamp(sa["mos"])).days), j) for j, sb in enumerate(b)
                        if sb.get("mos") and j not in used]
                if not cand or min(cand)[0] > match_days:
                    continue
                _, j = min(cand)
                used.add(j)
                matched += 1
                for k in diffs:
                    if sa.get(k) and b[j].get(k):
                        diffs[k].append(abs((pd.Timestamp(b[j][k]) - pd.Timestamp(sa[k])).days))
        toks = [r["tokens"]["output"] + r["tokens"].get("thinking", 0) for r in res.values() if r.get("tokens")]  # 청구되는 출력 = 출력 + 사고
        rows.append({"이름": name, "style": d.get("style", "full"), "effort": d.get("effort") or "기본", "필지": len(res),
                     "출력(+사고)토큰/필지": round(sum(toks) / len(toks)) if toks else None,
                     "시즌수/필지": round(sum(len(r["seasons"]) for r in res.values()) / max(len(res), 1), 2),
                     "시즌수 일치": f"{n_eq}/{len(common)}", "기준시즌 짝지음": f"{matched}/{total_ref}",
                     **{f"|Δ{k}|일": round(sum(v) / len(v), 1) if v else None for k, v in diffs.items()}})
    return pd.DataFrame(rows).set_index("이름")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """변형별 정답 수와 시도 수."""
    g = df.groupby("variant")
    return g[["window_correct", "any_season"]].sum().astype(int).assign(n=g.size())
