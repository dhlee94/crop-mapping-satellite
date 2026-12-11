"""기존 cropphen 입력(obs: {sos/peak/eos: DataFrame[field_id, date, value]}) -> LLM 프롬프트용 텍스트.

원본 코드는 건드리지 않고 이 어댑터에서만 변환한다. 값은 load_obs() 가 이미 NDVI 범위로 보정한 상태.
관측치는 같은 날짜가 여러 건일 수 있어 날짜별 평균으로 합치고, 보간(to_daily)은 하지 않는다 (결측은 결측 그대로 전달).
"""
from __future__ import annotations

import pandas as pd


def format_field_series(obs: dict[str, pd.DataFrame], field_id: str, year: int | None = None,
                        pad_days: int = 0, obs_flag: bool = False, slot_days: int = 5,
                        gap_min: int = 8) -> tuple[str, dict]:
    """한 필지의 관측을 'date,sos,peak,eos' CSV 텍스트로 변환.

    obs      : load_obs() 반환값과 같은 형태.
    year     : 지정하면 해당 연도(± pad_days)만.
    obs_flag : False 면 실제 관측 행만. 관측 간격이 gap_min 일 이상 벌어진 구간에는 slot_days 일마다 행을 끼워 넣어
               관측이 없던 시기를 눈에 보이게 한다 (구름 등).
               True / "col": 끼워 넣은 행은 값이 빈 칸이고 'obs' 열(관측 1, 없음 0)을 추가.
               "zero": 'obs' 열 없이 끼워 넣은 행의 모든 값을 0.000 으로 채운다 (0.000 = 관측 없음 표시).
    반환     : (CSV 텍스트, 요약 info{n_dates, first, last, max_gap_days})  -- info 는 실제 관측 기준
    """
    cols = {}
    for role, df in obs.items():
        g = df[df["field_id"] == field_id]
        cols[role] = g.groupby("date")["value"].mean()
    wide = pd.DataFrame(cols).sort_index()
    if year is not None:
        lo, hi = pd.Timestamp(f"{year}-01-01") - pd.Timedelta(days=pad_days), \
                 pd.Timestamp(f"{year}-12-31") + pd.Timedelta(days=pad_days)
        wide = wide[(wide.index >= lo) & (wide.index <= hi)]
    if wide.empty:
        raise ValueError(f"{field_id}: 관측치가 없습니다 (year={year}).")
    gaps = wide.index.to_series().diff().dt.days.dropna()
    info = dict(n_dates=len(wide), first=wide.index[0].date(), last=wide.index[-1].date(),
                max_gap_days=int(gaps.max()) if len(gaps) else 0)
    if not obs_flag:
        lines = ["date," + ",".join(wide.columns)]
        for d, row in wide.iterrows():
            lines.append(d.strftime("%Y-%m-%d") + "," + ",".join("" if pd.isna(v) else f"{v:.3f}" for v in row))
        return "\n".join(lines), info
    rows = [(d, 1, row) for d, row in wide.iterrows()]
    blank = ["" for _ in wide.columns]
    for a, b in zip(wide.index[:-1], wide.index[1:]):   # 큰 공백 구간에 빈 슬롯 삽입
        gap = (b - a).days
        if gap >= gap_min:
            rows += [(a + pd.Timedelta(days=slot_days * k), 0, None) for k in range(1, round(gap / slot_days))]
    rows.sort(key=lambda r: r[0])
    zero = obs_flag == "zero"
    lines = ["date," + ",".join(wide.columns) + ("" if zero else ",obs")]
    for d, flag, row in rows:
        vals = (["0.000"] * len(wide.columns) if zero else blank) if row is None else ["" if pd.isna(v) else f"{v:.3f}" for v in row]
        lines.append(d.strftime("%Y-%m-%d") + "," + ",".join(vals) + ("" if zero else f",{flag}"))
    info["n_missing_slots"] = sum(1 for r in rows if r[1] == 0)
    return "\n".join(lines), info


OBS_FLAG_NOTE = ("obs 열: 1 = 그 날짜에 유효한 관측이 있음, 0 = 약 5일 간격 관측 중 그 시기에 관측이 없었음"
                 "(구름 등으로 제외, 값은 빈 칸). 관측 없음은 곡선이 변했다는 뜻이 아니라 정보가 없다는 뜻이니 보간해서 해석하세요.")

OBS_ZERO_NOTE = ("값이 모두 0.000 인 행은 약 5일 간격 관측 중 그 시기에 관측이 없었다는 표시입니다(구름 등으로 제외). 실제 값이 0 이라는 뜻이 아니니 "
                 "곡선의 하락·수확으로 해석하지 말고 건너뛰어 앞뒤 관측으로 보간해서 해석하세요.")


def obs_note(obs_flag) -> str:
    return OBS_ZERO_NOTE if obs_flag == "zero" else OBS_FLAG_NOTE


# ------------------------------------------------------------------ 지역
# field_id = "<도>_<시군>:<id>" (geojson 파일명 <지역>_<작물>.geojson 에서 온 접두어). 기후대 힌트는 도 단위의 일반적 경향.
CLIMATE_HINTS = {
    "강원": "내륙 산지·고랭지가 많아 봄이 늦고 가을이 빠름. 파종·정식이 다른 지역보다 늦고 생육 기간이 짧은 편 (태백 등 고랭지 여름 배추).",
    "경기": "중부 내륙·서해안. 겨울 추위가 있고 여름 고온다습. 벼·콩 중심의 노지 1기작.",
    "충북": "내륙 분지, 일교차 큼. 겨울 추위가 강하고 여름 고온. 콩·배추·고랭지 작물 재배.",
    "충남": "서해안 평야. 벼·콩 중심 1기작, 마늘·양파 일부.",
    "경북": "내륙, 일교차 큼, 여름 고온 건조. 마늘·콩 재배 (의성 마늘 등).",
    "경남": "남부 해안·내륙, 온난. 겨울 작물 재배 가능, 콩·벼.",
    "전북": "서남부 평야, 온난. 벼·콩 중심.",
    "전남": "남서부 해안, 가장 온난한 육지부. 가을 정식 후 겨울을 나는 마늘·양파, 가을·봄 배추, 벼·콩 재배. 겨울에도 식생이 유지될 수 있음.",
    "제주": "아열대에 가까운 해양성 기후, 겨울이 따뜻함. 마늘·양파 등 월동 작물이 육지보다 이르게 자람.",
}


def parse_region(field_id: str) -> tuple[str, str]:
    """'충남_천안시:F007' -> ('충남', '천안시'). 형식이 다르면 ('', '')."""
    head = field_id.split(":", 1)[0]
    if "_" not in head:
        return "", ""
    do, sigun = head.split("_", 1)
    return do, sigun


def region_text(field_id: str) -> str:
    """프롬프트용 지역 문장. 알 수 없으면 빈 문자열."""
    do, sigun = parse_region(field_id)
    if not do:
        return ""
    hint = CLIMATE_HINTS.get(do, "")
    return f"지역: {do} {sigun}" + (f"\n기후 특성(참고): {hint}" if hint else "")
