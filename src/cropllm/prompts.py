"""시스템 프롬프트와 프롬프트(입력 텍스트) 생성 함수 모음.

- 1단계 통합형: SYSTEM_PROMPT(PlanetScope) / SYSTEM_PROMPT_S2 / SYSTEM_PROMPT_FUSION
- 2단계 파이프라인: stage1_system / STAGE2_SYSTEM, stage1_prompt / stage2_prompt (입력 변형 A/B/C/D)
"""
from __future__ import annotations

import pandas as pd

from .formatter import format_field_series, obs_note, region_text
from .schemas import CROP_LIST

SYSTEM_PROMPT = """\
당신은 위성 식생지수 시계열로 작물 생육 단계를 판독하는 원격탐사 농학 전문가입니다.

[입력]
- 한 필지의 위성(PlanetScope) 식생지수 관측 CSV: date, sos, peak, eos 열. 세 열은 서로 다른 지수
  (sos=MSAVI, peak/eos=NDRE 또는 GNDVI)이며 모두 NDVI 범위(대략 0.15~0.88)로 보정된 값입니다.
  sos 열은 토양 영향이 작아 초기 green-up 판단에, peak/eos 열은 고밀도 캐노피 포화가 덜해 정점·노화 판단에 유리합니다.
- 위 세 열 외에 추가 열이 있을 수 있습니다: ndvi(일반 식생지수, 고밀도에서 포화), pri(광화학반사지수, 값이 낮아질수록
  엽록소/카로티노이드 비 변화로 스트레스·노화 신호. NDVI 범위로 보정되지 않은 원시값).
- 필지는 대한민국 노지 재배지이며 대상 작물 후보는 콩, 벼, 마늘, 양파, 배추 등입니다.

[데이터 품질]
- 구름·그림자·센서 오차로 관측이 불규칙하고 결측(빈 칸)과 노이즈(급격한 단발성 하락/상승)가 섞여 있습니다.
- 단발성 이상치는 무시하고 전후 관측으로 이어지는 추세를 보세요. 관측 공백이 긴 구간은 보간으로 추정했음을 reasoning 에 밝히세요.

[정의]
- 곡선이 한 해에 두 번 이상 솟으면(예: 겨울~봄 시즌 + 여름 시즌) 각각을 별개 시즌으로 봅니다. 억지로 시즌을 만들지 마세요.
- sos: 지속적 상승이 시작되는 날(green-up 시작). mos: 곡선 최대(최성기). eos: 지속적 하락이 끝나가는 날(생육 종료/성숙·수확기 하락).
- 날짜는 관측된 범위 안에서 YYYY-MM-DD 로. 근거가 부족하면 억지로 채우지 말고 null 로 두세요. 순서는 sos <= mos <= eos.

[작물 분류]
- 파종/정식 시기, 생육 기간 길이, 정점 값과 시기, 곡선 형태(단봉/이모작/겨울작물의 연초 높은 값 등)로 추정합니다.
  예) 마늘·양파는 가을 정식 후 겨울을 넘기고 늦봄~초여름에 수확, 콩은 5~6월 파종 후 9~10월 성숙,
  벼는 이앙 후 7~8월 정점, 배추는 단기(봄/가을) 재배.
- 지역과 기후 특성은 참고용 약한 단서일 뿐 작물을 단정하는 근거로 쓰지 말고, 곡선 형태와 시기를 우선하세요.
- 후보 확률은 % 이며 합계 100. 확신이 낮으면 확률을 분산시키세요.
- reasoning 은 간결하게 핵심 수치(날짜, 값, 기간)를 인용하세요.
"""


_S2_INPUT = """\
[입력]
- 한 필지의 위성(Sentinel-2) 관측 CSV: date 와 여러 열. 열 이름은 식생지수(ndvi, ndre, msavi, gndvi, savi, osavi, ndmi, nbr)
  또는 원시 밴드 반사율(B01~B12, B8A; 값 0~1)입니다. 값은 필지 내 평균이며 보정하지 않은 원시값입니다.
  지수 설명: ndvi 일반 식생(고밀도에서 포화), ndre 레드엣지(엽록소, 포화 덜함), msavi/savi/osavi 토양 영향 보정,
  gndvi 녹색 기반 엽록소, ndmi/nbr 은 SWIR 기반으로 수분·건조·수확 후 노지 상태에 민감합니다.
- 관측은 약 5일 간격이고 구름 낀 장면은 이미 제외되어 날짜가 듬성할 수 있습니다.
- 관측 기간은 약 1년(2025-10 ~ 2026-10)이라 한 필지에 시즌이 둘 이상(월동 작물 후 여름 작물 등)일 수 있습니다.
  가장 뚜렷한 주 생육 시즌을 기준으로 phenology 와 crop_classification 을 채우고, 그 밖에 뚜렷한 다른 시즌이 있으면
  additional_seasons 에 시즌별 작물·날짜를 담으세요. 시즌이 하나뿐이면 additional_seasons 는 빈 배열입니다.
- 필지는 대한민국 노지 재배지이며 대상 작물 후보는 콩, 벼, 마늘, 양파, 배추 등입니다.
"""
_FUSION_INPUT = """[입력]
- 한 필지의 위성 관측 CSV: date 와 여러 열. 열 이름 접두어가 센서입니다.
  ps_* = PlanetScope(3m, 거의 매일 관측되나 구름으로 빠진 날 있음), s2_* = Sentinel-2(10~20m, 약 5일 간격).
  뒤의 이름은 식생지수(ndvi, ndre, msavi 등)이며 값은 필지 내 평균, 센서가 달라 같은 날 값이 서로 다를 수 있고
  보정하지 않은 원시값입니다. ndvi 일반 식생(고밀도에서 포화), ndre 레드엣지(엽록소), msavi 토양 영향 보정.
- 한 센서만 관측된 날은 다른 센서 열이 빈 칸입니다(값을 채우지 않음). 두 센서가 같은 방향의 변화를 보이면 신뢰하고,
  한쪽만 튀는 값은 노이즈로 보세요. 날짜 간격은 PlanetScope 쪽이 촘촘하니 날짜 판단에 우선 참고하세요.
- 관측 기간은 약 1년(2025-10 ~ 2026-10)이라 한 필지에 시즌이 둘 이상(월동 작물 후 여름 작물 등)일 수 있습니다.
  가장 뚜렷한 주 생육 시즌을 기준으로 phenology 와 crop_classification 을 채우고, 그 밖에 뚜렷한 다른 시즌이 있으면
  additional_seasons 에 시즌별 작물·날짜를 담으세요. 시즌이 하나뿐이면 additional_seasons 는 빈 배열입니다.
- 필지는 대한민국 노지 재배지이며 대상 작물 후보는 콩, 벼, 마늘, 양파, 배추 등입니다.
"""
SYSTEM_PROMPT_FUSION = SYSTEM_PROMPT[:SYSTEM_PROMPT.index("[입력]")] + _FUSION_INPUT + "\n" + SYSTEM_PROMPT[SYSTEM_PROMPT.index("[데이터 품질]"):]
_i, _j = SYSTEM_PROMPT.index("[입력]"), SYSTEM_PROMPT.index("[데이터 품질]")
SYSTEM_PROMPT_S2 = SYSTEM_PROMPT[:_i] + _S2_INPUT + "\n" + SYSTEM_PROMPT[_j:]


# ---------------------------------------------------------------- 프롬프트
_INPUT_DESC = {
    "ps": "열은 PlanetScope 식생지수(sos=MSAVI, peak/eos=NDRE 등, NDVI 범위로 보정됨)입니다. 거의 매일 관측되나 구름으로 빠진 날이 있습니다.",
    "s2": "열은 Sentinel-2 식생지수(ndvi, ndre, msavi, ...) 또는 원시 밴드 반사율(B01~B12, B8A; 0~1)이며 필지 내 평균 원시값입니다. 약 5일 간격입니다.",
    "fusion": "열 접두어가 센서입니다: ps_* = PlanetScope(거의 매일), s2_* = Sentinel-2(약 5일). 한 센서만 관측된 날은 다른 센서 열이 빈 칸이며 값은 보정하지 않은 원시값입니다.",
}
_COMMON_QUALITY = """\
[데이터 품질]
- 구름·그림자·센서 오차로 관측이 불규칙하고 결측(빈 칸)과 단발성 노이즈가 섞여 있습니다. 단발성 이상치는 무시하고 전후 추세를 보세요.
"""

STAGE1_SYSTEM = """\
당신은 위성 식생지수 시계열에서 작물 생육 시즌을 찾아내는 원격탐사 농학 전문가입니다. 작물 종류는 판단하지 않습니다.

[입력]
- 한 필지의 위성 관측 CSV (date + 여러 열). {desc}
- 관측 기간은 약 1년이라 한 필지에 시즌이 둘 이상(월동 작물 후 여름 작물, 이모작 등)일 수 있습니다.
- 필지는 대한민국 노지 재배지입니다. 지역·기후 정보는 참고용 약한 단서입니다.

""" + _COMMON_QUALITY + """
[할 일]
- 곡선이 솟았다 내려가는 하나하나를 별개 시즌으로 구분해 시간순으로 모두 나열하세요. 억지로 시즌을 만들거나 나누지 마세요.
  관측 기간의 시작이나 끝에 걸쳐 일부만 보이는 시즌은 보이는 부분만 적고, 못 본 날짜는 null 로 두세요.
- sos: 지속적 상승이 시작되는 날. mos: 곡선 최대일. eos: 지속적 하락이 끝나가는 날(성숙·수확기). 순서는 sos <= mos <= eos.
- 날짜는 관측된 범위 안에서 YYYY-MM-DD. note 에는 핵심 수치(날짜, 값)를 간결하게 인용하세요.
"""

STAGE2_SYSTEM = """\
당신은 위성 식생지수 시계열과 재배 시기로 작물을 판별하는 원격탐사 농학 전문가입니다.

[입력]
- 필지 지역, 이미 추출된 생육 시즌 목록(번호, sos/mos/eos 날짜), 그리고 경우에 따라 필지의 전체 시계열 CSV와 시즌별 요약값.
- 시계열이 주어지면 시즌 밖의 구간(앞뒤 시즌)도 단서입니다. 예: 같은 필지에서 겨울~봄 시즌 뒤에 여름 시즌이 있으면 이모작입니다.
- 필지는 대한민국 노지 재배지입니다.

[할 일]
- 시즌마다 작물을 {crops} 중 하나로 고르세요. 어느 것도 맞지 않으면 기타.
- 시즌당 정확히 하나의 답을 내고 season_no 는 입력 번호와 같아야 합니다.
- 주 단서는 파종·수확 시기와 생육 기간, 곡선 모양입니다. 예) 마늘·양파는 가을 정식 후 월동, 늦봄~초여름 수확.
  콩은 5~6월 파종 후 9~10월 성숙, 벼는 이앙 후 7~8월 정점, 배추는 단기(봄/가을) 재배.
- 지역·기후는 참고용 약한 단서일 뿐 곡선과 시기를 우선하세요. 확신이 낮으면 probability 를 낮추세요.
""".replace("{crops}", ", ".join(CROP_LIST))


STAGE1_STYLES = ("full", "short", "min")   # 1단계 출력 길이: 현재 방식 / 서술 길이 제한 / 서술 필드 제거(날짜만)
_NOTE_FULL = "note 에는 핵심 수치(날짜, 값)를 간결하게 인용하세요."
_NOTE_SHORT = ("서술은 최소화하세요: 각 시즌의 note 는 15자 이내 한 구절, 마지막 reasoning 은 한 문장(40자 이내)으로 쓰고, "
               "수치 인용이나 긴 설명은 하지 마세요.")
_NOTE_MIN = "시즌의 날짜 외에 설명은 쓰지 않습니다."


def stage1_system(sensor: str, style: str = "full") -> str:
    """style: full(기존) / short(note·reasoning 길이 제한) / min(note·reasoning 없이 날짜만, SeasonListMin 스키마와 함께 사용)."""
    if style not in STAGE1_STYLES:
        raise ValueError(f"style 은 {STAGE1_STYLES} 중 하나")
    s = STAGE1_SYSTEM.replace("{desc}", _INPUT_DESC.get(sensor, _INPUT_DESC["ps"]))
    return s.replace(_NOTE_FULL, {"full": _NOTE_FULL, "short": _NOTE_SHORT, "min": _NOTE_MIN}[style])


# ---------------------------------------------------------------- 입력 생성
def stage1_prompt(obs, field_id: str, use_region: bool = True, obs_flag: bool = False) -> str:
    csv, info = format_field_series(obs, field_id, None, obs_flag=obs_flag)
    region = region_text(field_id) if use_region else ""
    return (f"필지: {field_id}\n" + (region + "\n" if region else "") +
            f"관측 {info['n_dates']}일치, {info['first']} ~ {info['last']}, 최대 관측 공백 {info['max_gap_days']}일\n"
            + (obs_note(obs_flag) + "\n" if obs_flag else "") +
            f"\n```csv\n{csv}\n```\n\n위 시계열의 생육 시즌을 모두 찾으세요.")


def resolve_seasons(obs, field_id: str, seasons: list[dict]) -> list[dict]:
    """sos/eos 가 null 이면 관측 구간의 처음/끝으로 채우고 표시(sos_note/eos_note)를 붙인다.
    (관측 시작 전부터 또는 관측 종료 후까지 이어지는 시즌을 1단계가 날짜로 못 박지 못한 경우)"""
    dates = pd.concat([df.loc[df["field_id"] == field_id, "date"] for df in obs.values()])
    first, last = dates.min().date().isoformat(), dates.max().date().isoformat()
    out = []
    for s in seasons:
        s = dict(s)
        if not s.get("sos"):
            s["sos"], s["sos_note"] = first, "관측 시작일로 대체, 실제로는 그 이전부터 진행 중일 수 있음"
        if not s.get("eos"):
            s["eos"], s["eos_note"] = last, "관측 종료일로 대체, 실제로는 그 이후까지 이어질 수 있음"
        out.append(s)
    return out


def season_summary(obs, field_id: str, seasons: list[dict]) -> str:
    """시즌 구간 안에서 열별 최댓값/날짜, 시즌 시작·종료 값, 평균 (코드로 계산, LLM 호출 없음)."""
    lines = []
    for i, s in enumerate(seasons, 1):
        a, b = s.get("sos"), s.get("eos")
        if not (a and b):
            lines.append(f"시즌 {i}: sos 또는 eos 가 없어 요약 생략")
            continue
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        parts = [f"시즌 {i} ({a.date()} ~ {b.date()}, {(b - a).days}일)"]
        for name, df in obs.items():
            d = df[(df["field_id"] == field_id) & (df["date"] >= a) & (df["date"] <= b)].sort_values("date")
            if d.empty:
                parts.append(f"  {name}: 구간 내 관측 없음")
                continue
            pk = d.loc[d["value"].idxmax()]
            parts.append(f"  {name}: 최대 {pk['value']:.3f} ({pk['date'].date()}), 시작 {d['value'].iloc[0]:.3f}, "
                         f"종료 {d['value'].iloc[-1]:.3f}, 평균 {d['value'].mean():.3f}, 관측 {len(d)}회")
        lines.append("\n".join(parts))
    return "\n".join(lines)


def stage2_prompt(obs, field_id: str, seasons: list[dict], variant: str = "B", sensor: str = "ps",
                  use_region: bool = True, extra_text: str = "", obs_flag: bool = False) -> str:
    """variant: A 날짜+지역 / B + 전체 시계열 / C + 시즌별 요약값 / D + 여름 곡선 지표(extra_text, features.features_text)."""
    if variant not in ("A", "B", "C", "D"):
        raise ValueError("variant 는 A, B, C, D 중 하나")
    if variant == "D" and not extra_text:
        raise ValueError("variant D 는 extra_text(곡선 지표)가 필요합니다")
    region = region_text(field_id) if use_region else ""
    out = [f"필지: {field_id}", region] if region else [f"필지: {field_id}"]
    seasons = resolve_seasons(obs, field_id, seasons)
    out.append("\n[추출된 생육 시즌]")
    for i, s in enumerate(seasons, 1):
        notes = "".join(f"  ({s[k]})" for k in ("sos_note", "eos_note") if k in s)
        out.append(f"{i}. sos={s['sos']}  mos={s.get('mos')}  eos={s['eos']}{notes}")
    if not seasons:
        out.append("(시즌 없음)")
    if variant in ("B", "C", "D"):
        csv, _ = format_field_series(obs, field_id, None, obs_flag=obs_flag)
        out.append(f"\n[전체 시계열] {_INPUT_DESC.get(sensor, '')}" + (f"\n{obs_note(obs_flag)}" if obs_flag else "")
                   + f"\n```csv\n{csv}\n```")
    if variant == "C":
        out.append("\n[시즌별 요약값]\n" + season_summary(obs, field_id, seasons))
    if variant == "D":
        out.append("\n" + extra_text)
    out.append("\n각 시즌의 작물을 분류하세요.")
    return "\n".join(out)
