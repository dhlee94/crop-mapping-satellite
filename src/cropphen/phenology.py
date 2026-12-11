"""단일 필지 일 단위 식생지수 시계열 -> Peak / SOS / EOS 추출 (4-Phase 파이프라인).

단계별 전담 지수 (소스별 값은 ROLE_INDICES):
  SOS  : MSAVI  (토양 배경 영향을 줄여 초기 green-up 을 포착)
  Peak : NDRE   (red-edge, 고밀도 캐노피에서 NDVI 포화 완화)  / arps 소스는 GNDVI
  EOS  : NDRE   (엽록소 감소에 민감)                          / arps 소스는 GNDVI
각 입력 시계열은 loader.scale_to_ndvi() 로 NDVI 와 같은 값 범위로 맞춘 뒤 넣는다 (임계값 공용).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


@dataclass
class CropConfig:
    """작물 특성 프로필. 값 범위 임계값은 NDVI 범위 기준이다 (다른 지수는 scale_to_ndvi 로 보정해서 넣는다)."""
    name: str = "soybean"
    peak_threshold: float = 0.6   # 이 값 미만의 봉우리는 잡초/이모작 노이즈로 제거
    min_ndvi: float = 0.25        # SOS 안전장치 하한
    window: int = 31              # Savitzky-Golay 창(일)
    polyorder: int = 3
    rise_reach: float = 0.45      # SOS: 첫 상승 구간은 값이 이 이상까지 올라가야 함 (구간은 0.2~0.5 대역을 지나는 상승)
    rise_avg_days: int = 7        # SOS: a1의 N일 이동평균이 양수이면 상승세로 인정
    sos_a2_frac: float = 0.5      # SOS: 구간 내 a2 최댓값의 이 비율을 처음 넘는 날 (1.0 이면 argmax)
    max_gap: int = 20             # 상승/하락 구간 안의 짧은 역행(노이즈) 허용 일수


PRESETS = {
    "soybean": CropConfig("soybean", 0.6, 0.25, window=21, max_gap=10),
}

# 소스별 단계 전담 지수. arps 에는 red-edge(NDRE) 가 없어 GNDVI 로 대체한다.
ROLE_INDICES = {
    "ps":   dict(sos="msavi", peak="ndre",  eos="ndre"),
    "arps": dict(sos="msavi", peak="gndvi", eos="gndvi"),
}

ANCHOR_WINDOW = 60   # Peak 지수의 Peak 에서 이 일수 이내의 SOS 지수 봉우리만 같은 시즌의 Peak 후보로 본다
ANCHOR_FRAC = 0.85   # 후보 중 최댓값의 이 비율 이상이면 '정점에 근접한' 봉우리


def role_indices(source: str = "ps") -> dict:
    """source 이름(ps, ps_obs, fusion_ps, arps, arps_obs, fusion_arps ...) -> {sos, peak, eos: index}."""
    return ROLE_INDICES["arps" if "arps" in source else "ps"]


@dataclass
class PhenologyResult:
    peak: int                                  # 0-based 일 인덱스 (1월 1일 = 0)
    sos: int
    eos: int
    peak_date: date
    sos_date: date
    eos_date: date
    sos_smooth: np.ndarray                     # SOS 를 찾은 지수의 평활 곡선
    a1: np.ndarray                             # 그 곡선의 1차/2차 미분
    a2: np.ndarray
    peak_candidates: list[int]
    peak_smooth: Optional[np.ndarray] = None   # Peak 를 찾은 지수의 평활 곡선
    eos_smooth: Optional[np.ndarray] = None    # EOS 를 찾은 지수의 평활 곡선


class PhenologyError(ValueError):
    pass


class NoPeakError(PhenologyError):
    """곡선의 최댓값이 peak_threshold 에 못 미침 -> 해당 작물의 생육 곡선이 아닌 필지(작물 부적합/휴경 등)."""


# ---------------------------------------------------------------- Phase 1
def smooth_and_derivatives(series: np.ndarray, cfg: CropConfig):
    n = len(series)
    if n < cfg.window:
        raise PhenologyError(f"시계열 길이({n})가 window({cfg.window})보다 짧습니다.")
    kw = dict(window_length=cfg.window, polyorder=cfg.polyorder, mode="interp")
    smooth = savgol_filter(series, **kw)
    a1 = savgol_filter(series, deriv=1, delta=1.0, **kw)
    a2 = savgol_filter(series, deriv=2, delta=1.0, **kw)
    return smooth, a1, a2


# ---------------------------------------------------------------- Phase 2
def find_peak(smooth, a1, cfg: CropConfig):
    """a1 이 + -> - 로 넘어가는 지점 중 값이 가장 큰 것. (peak, 전체 후보) 를 반환."""
    sign = np.sign(a1)  # 0 을 정확히 밟는 경우(+,0,-)도 처리하기 위해 부호 기준 사용
    cands = []
    for i in range(len(a1) - 1):
        if sign[i] > 0 and sign[i + 1] <= 0:
            j = i + 1  # 0 이 연속되면 끝까지 건너뛰어 음수로 이어지는지 확인
            while j < len(a1) and sign[j] == 0:
                j += 1
            if j < len(a1) and sign[j] < 0:
                cands.append(i if abs(a1[i]) <= abs(a1[i + 1]) else i + 1)  # |a1| 이 더 작은 쪽을 정점으로
    all_cands = list(cands)
    cands = [i for i in cands if smooth[i] >= cfg.peak_threshold]
    if not cands:
        raise NoPeakError(
            f"peak_threshold={cfg.peak_threshold} 이상인 봉우리가 없습니다 (후보 {len(all_cands)}개)."
        )
    return max(cands, key=lambda i: smooth[i]), all_cands


def _extend(ok: np.ndarray, start: int, step: int, max_gap: int) -> int:
    """start에서 step 방향으로 ok가 True인 구간을 확장. max_gap일 이하의 False 구간은 건너뜀.
    구간의 마지막 True 인덱스를 반환 (start 자신은 ok가 아니어도 출발점)."""
    last, i, n = start, start + step, len(ok)
    while 0 <= i < n:
        if ok[i]:
            last = i
        elif abs(i - last) > max_gap:
            break
        i += step
    return last


def _first_run(ok: np.ndarray, min_len: int, vals: np.ndarray | None = None, vmin: float = -np.inf):
    """ok가 True로 min_len 이상 연속되고 구간 끝 값(vals)이 vmin 이상인 첫 구간의 [시작, 끝). 없으면 None."""
    i, n = 0, len(ok)
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            if j - i >= min_len and (vals is None or vals[j - 1] >= vmin):
                return i, j
            i = j
        else:
            i += 1
    return None


# ---------------------------------------------------------------- Phase 3
def find_sos(smooth, a1, a2, peak: int, cfg: CropConfig) -> int:
    a1r = pd.Series(a1).rolling(cfg.rise_avg_days, center=True, min_periods=1).mean().to_numpy()
    start = _extend(a1r > 0, peak, -1, cfg.max_gap)  # Peak에서 거꾸로 내려가며 a1 > 0 이 이어지는 구간
    if start == peak:
        raise PhenologyError("Peak 이전에 상승 구간(a1>0)이 없습니다.")
    seg = np.arange(start, peak)
    # 메인 상승 구간 안에서, 이동평균 a1>0 이 이어지며 값이 rise_reach 에 도달하는 '첫' 구간
    run = _first_run(a1r[seg] > 0, 1, smooth[seg], cfg.rise_reach)
    if run is not None:
        seg = seg[run[0]:run[1]]
    a2s = a2[seg]
    sos = int(seg[np.argmax(a2s >= cfg.sos_a2_frac * a2s.max())])  # 가속도가 처음 크게 오른 날
    if smooth[sos] < cfg.min_ndvi:  # Clamping: 하한 미만이면 구간 내에서 하한을 처음 넘는 날로 재조정
        above = seg[smooth[seg] >= cfg.min_ndvi]
        sos = int(above[0]) if len(above) else peak
    return sos


def _sos_anchors(sm_s, a1_s, peak: int, cfg: CropConfig) -> list[int]:
    """SOS 를 찾을 때 시도할 기준점 후보 (우선순위 순).

    지수마다 Peak 날짜가 13~25일 어긋나므로(NDRE 가 늦음) NDRE Peak 를 그대로 쓰면 MSAVI 는 이미 하락 중이라
    상승 구간을 못 찾는다. 그래서 Peak ±ANCHOR_WINDOW 일 안의 MSAVI 봉우리 중,
      1) 최댓값의 ANCHOR_FRAC 이상인 '정점 근접' 봉우리를 이른 순으로 (정점 직전의 홈(notch)·2단계 상승에서
         홈 이후의 마지막 작은 상승만 보고 SOS 를 늦게 잡는 것을 막는다),
      2) 나머지를 높은 순으로, 3) 마지막으로 Peak 를 시도한다.
    """
    try:
        own = [c for c in find_peak(sm_s, a1_s, cfg)[1]
               if sm_s[c] >= cfg.peak_threshold and abs(c - peak) <= ANCHOR_WINDOW]
    except NoPeakError:
        own = []
    if not own:
        return [peak]
    top = max(sm_s[c] for c in own)
    near = sorted(c for c in own if sm_s[c] >= ANCHOR_FRAC * top)
    rest = sorted((c for c in own if c not in near), key=lambda c: -sm_s[c])
    return near + rest + [peak]


# ---------------------------------------------------------------- Phase 4
def find_eos(a1, peak: int, cfg: CropConfig) -> int:
    end = _extend(a1 < 0, peak, +1, cfg.max_gap)
    if end == peak:
        raise PhenologyError("Peak 이후에 하락 구간(a1<0)이 없습니다.")
    seg = np.arange(peak + 1, end + 1)
    return int(seg[np.argmin(a1[seg])])


# ---------------------------------------------------------------- Pipeline
def _as_daily(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        raise PhenologyError("NaN이 있습니다. 보간을 먼저 완료하세요.")
    return x


def extract_phenology(sos_series, year: int, cfg: CropConfig | str = "soybean",
                      peak_series=None, eos_series=None) -> PhenologyResult:
    """각 입력은 1월 1일부터 시작하는 일 단위 배열 (365/366개), NDVI 범위로 보정된 값.

    sos_series  : SOS 용 (기본 MSAVI)      peak_series : Peak 용 (기본 NDRE/GNDVI)
    eos_series  : EOS 용 (기본 NDRE/GNDVI)  -- None 이면 peak_series(없으면 sos_series)로 대체(단일 지수 모드)
    순서: Peak(peak_series) -> SOS(sos_series, 위 Peak 이전 구간) -> EOS(eos_series, 위 Peak 이후 구간)
    """
    if isinstance(cfg, str):
        cfg = PRESETS[cfg]
    sos_series = _as_daily(sos_series)
    peak_series = sos_series if peak_series is None else _as_daily(peak_series)
    eos_series = peak_series if eos_series is None else _as_daily(eos_series)
    if not (len(sos_series) == len(peak_series) == len(eos_series)):
        raise PhenologyError("세 시계열의 길이가 같아야 합니다.")
    jan1 = date(year, 1, 1)
    dates = [jan1 + timedelta(days=i) for i in range(len(sos_series))]

    sm_s, a1_s, a2_s = smooth_and_derivatives(sos_series, cfg)
    sm_p, a1_p, _ = smooth_and_derivatives(peak_series, cfg)
    sm_e, a1_e, _ = smooth_and_derivatives(eos_series, cfg)
    peak, cands = find_peak(sm_p, a1_p, cfg)
    sos, err = None, None
    for anchor in _sos_anchors(sm_s, a1_s, peak, cfg):
        try:
            sos = find_sos(sm_s, a1_s, a2_s, anchor, cfg)
            break
        except PhenologyError as e:
            err = err or e
    if sos is None:
        raise err
    eos = find_eos(a1_e, peak, cfg)
    return PhenologyResult(peak, sos, eos, dates[peak], dates[sos], dates[eos],
                           sm_s, a1_s, a2_s, cands, sm_p, sm_e)
