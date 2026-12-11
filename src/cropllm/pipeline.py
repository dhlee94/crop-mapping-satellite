"""2단계 파이프라인 실행 함수.

  1단계 (시즌 추출, 중간 가격 모델): 시계열 -> 생육 시즌 목록(sos/mos/eos). 작물은 묻지 않는다.
  2단계 (작물 분류, 싼 모델)       : 1단계 시즌 + 지역 (+ 시계열, + 요약값, + 곡선 지표) -> 시즌별 작물 (고정 목록).

2단계 입력 변형: A 날짜+지역 / B + 전체 시계열 / C + 시즌별 요약값 / D + 여름 곡선 지표 (cropllm.features).
1단계 결과는 JSON 으로 저장해 두면 2단계를 모델·입력만 바꿔 1단계 비용 없이 반복할 수 있다.
"""
from __future__ import annotations

from .prompts import STAGE2_SYSTEM, stage1_prompt, stage1_system, stage2_prompt
from .schemas import SeasonCrops, SeasonList, SeasonListMin


def run_stage1(an, obs, field_id: str, sensor: str, use_region: bool = True, style: str = "full",
               obs_flag: bool = False) -> SeasonList | SeasonListMin:
    """style: full(기존) / short(서술 길이 제한) / min(날짜만, SeasonListMin). 출력 토큰 수만 다르고 입력은 같다."""
    schema = SeasonListMin if style == "min" else SeasonList
    return an.call(stage1_prompt(obs, field_id, use_region, obs_flag), schema, stage1_system(sensor, style))


def run_stage2(an, obs, field_id: str, seasons: list[dict], variant: str, sensor: str, use_region: bool = True,
               extra_text: str = "", obs_flag: bool = False) -> SeasonCrops:
    r = an.call(stage2_prompt(obs, field_id, seasons, variant, sensor, use_region, extra_text, obs_flag), SeasonCrops, STAGE2_SYSTEM)
    if len(r.crops) != len(seasons):
        print(f"  [경고] 시즌 {len(seasons)}개인데 답 {len(r.crops)}개")
    return r
