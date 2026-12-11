"""2단계 변형 D 용 '여름 곡선 지표' (코드로 계산, LLM 호출 없음).

필지의 5/15~10/31 구간에서 콩 vs 벼 구분에 쓸 만했던 지표를 계산한다 (separability2.py 에서 찾은 것):
  ndre/ndvi 정점 날짜, ndre 상승 대비 하강 기간 비, NIR(B08) 정점 값, 8월 상순·9월 상순의 녹색(B03)/레드엣지(B05) 중앙값.
참고 기준값(콩/벼 중앙값)은 REF_REGIONS 의 라벨 필지에서 계산해 results/ref_features.json 에 캐시한다.
평가 필지가 REF_REGIONS 에 들어 있으면 기준값에 누수가 생기므로, 평가는 그 밖의 지역으로 해야 한다.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .data.s2 import field_crops, load_s2_obs

REF_REGIONS = ["전남_화순군", "경기_연천군", "경기_이천시"]
REF_FILE = PATHS.LLM_RESULTS / "ref_features.json"   # 기준값 캐시
NEED_INDICES = ["ndvi", "ndre", "ndmi", "mndwi", "bsi", "nirv", "psri"]
NEED_BANDS = ["B03", "B05", "B08"]
START, END = "2026-05-15", "2026-10-31"
LABELS = {  # 키 -> (표시 이름, 날짜형 여부)
    "ndre_peak": ("NDRE 정점 날짜", True), "ndvi_peak": ("NDVI 정점 날짜", True),
    "ndre_rise_over_fall": ("NDRE 상승기간/하강기간", False), "B08_peak": ("NIR(B08) 정점 값", False),
    "B05_aug": ("B05(레드엣지1) 8/1~15 중앙값", False), "B05_sep": ("B05(레드엣지1) 9/1~15 중앙값", False),
    "B03_aug": ("B03(녹색) 8/1~15 중앙값", False), "B03_sep": ("B03(녹색) 9/1~15 중앙값", False),
    # --- 추가: SWIR 담수 신호와 새 지수 (5/15~7/15 구간의 극값: 이앙 시기가 지역마다 달라 고정 반월 대신 구간 극값)
    "ndmi_max_early": ("NDMI 5/15~7/15 최댓값 (담수 시 높음)", False),
    "mndwi_max_early": ("MNDWI 5/15~7/15 최댓값 (담수 시 높음)", False),
    "bsi_min_early": ("BSI 5/15~7/15 최솟값 (담수 시 낮음)", False),
    "nirv_peak": ("NIRv 정점 값", False), "psri_aug": ("PSRI 8/1~15 중앙값 (황변)", False),
}
EARLY = ("2026-05-15", "2026-07-15")


def _series(df: pd.DataFrame, fid: str) -> pd.Series:
    d = df[(df["field_id"] == fid) & (df["date"] >= START) & (df["date"] <= END)]
    return d.groupby("date").value.mean().sort_index()


def _daily(s: pd.Series) -> pd.Series:
    return s.resample("D").mean().interpolate()


def field_features(obs: dict, fid: str) -> dict:
    """obs 에는 ndvi, ndre, B03, B05, B08 이 있어야 한다. 관측이 부족하면 해당 값은 NaN."""
    out = {k: np.nan for k in LABELS}
    out["n_early"] = 0   # 5/15~7/15 구간의 유효 관측 수 (기준값 없음, 신뢰도 표시용)
    s = {k: _series(obs[k], fid) for k in NEED_INDICES + NEED_BANDS}
    e = {k: s[k][EARLY[0]:EARLY[1]] for k in ("ndmi", "mndwi", "bsi")}
    out["n_early"] = int(len(e["ndmi"]))
    for key, name, fn in (("ndmi_max_early", "ndmi", "max"), ("mndwi_max_early", "mndwi", "max"), ("bsi_min_early", "bsi", "min")):
        if len(e[name]) >= 2:
            out[key] = float(getattr(e[name], fn)())
    if len(s["nirv"]) >= 8:
        out["nirv_peak"] = float(_daily(s["nirv"]).max())
    x = s["psri"]["2026-08-01":"2026-08-15"]
    if len(x):
        out["psri_aug"] = float(x.median())
    for name in ("ndre", "ndvi"):
        if len(s[name]) >= 8:
            d = _daily(s[name]); pk = d.idxmax()
            out[f"{name}_peak"] = pk.day_of_year
            if name == "ndre":
                rise = (pk - d[:pk].idxmin()).days or 1; fall = (d.index[-1] - pk).days or 1
                out["ndre_rise_over_fall"] = rise / fall
    if len(s["B08"]) >= 8:
        out["B08_peak"] = _daily(s["B08"]).max()
    for b in ("B05", "B03"):
        for tag, (a, z) in (("aug", ("2026-08-01", "2026-08-15")), ("sep", ("2026-09-01", "2026-09-15"))):
            x = s[b][a:z]
            if len(x):
                out[f"{b}_{tag}"] = float(x.median())
    return out


def load_feature_obs(fields: list[str]) -> dict:
    return load_s2_obs(NEED_INDICES, NEED_BANDS, fields=list(fields))


def build_reference(regions=REF_REGIONS) -> dict:
    lab = field_crops()
    rows = []
    for reg in regions:
        ids = lab[lab.isin(["콩", "벼"]) & lab.index.str.startswith(reg + ":")]
        obs = load_feature_obs(ids.index)
        for fid, crop in ids.items():
            rows.append(dict(crop=crop, **field_features(obs, fid)))
    df = pd.DataFrame(rows)
    ref = {k: {c: float(df.loc[df.crop == c, k].median()) for c in ("콩", "벼")} for k in LABELS}
    ref["_meta"] = dict(regions=regions, n={c: int((df.crop == c).sum()) for c in ("콩", "벼")})
    REF_FILE.write_text(json.dumps(ref, ensure_ascii=False, indent=1), encoding="utf-8")
    return ref


def get_reference() -> dict:
    ref = json.loads(REF_FILE.read_text(encoding="utf-8")) if REF_FILE.is_file() else None
    if ref is None or any(k not in ref for k in LABELS):   # 지표가 늘어나면 기준값을 다시 계산 (LLM 호출 없음)
        ref = build_reference()
    return ref


def _fmt(v, is_date: bool) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "계산 불가"
    return date.fromordinal(date(2026, 1, 1).toordinal() + int(round(v)) - 1).strftime("%m-%d") if is_date else f"{v:.3f}"


def features_text(obs: dict, fid: str, ref: dict | None = None) -> str:
    ref = ref or get_reference()
    f = field_features(obs, fid)
    m = ref["_meta"]
    lines = ["[여름 곡선 지표] (5/15~10/31 구간, 코드로 계산)",
             f"참고 기준값은 {', '.join(r.replace('_', ' ') for r in m['regions'])}의 라벨 필지에서 계산한 중앙값"
             f"(콩 {m['n']['콩']}개, 벼 {m['n']['벼']}개)이며 지역·연도에 따라 달라질 수 있습니다. 콩과 벼를 가를 때만 참고하고,"
             " 마늘·양파·배추 등에는 해당하지 않습니다. 지표 하나로 단정하지 말고 곡선과 종합하세요.",
             "항목 | 이 필지 | 콩 기준 | 벼 기준"]
    for k, (name, isd) in LABELS.items():
        lines.append(f"{name} | {_fmt(f[k], isd)} | {_fmt(ref[k]['콩'], isd)} | {_fmt(ref[k]['벼'], isd)}")
    return "\n".join(lines)
