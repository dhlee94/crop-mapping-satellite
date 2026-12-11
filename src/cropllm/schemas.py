"""LLM 출력 Pydantic 스키마 (Structured Output 용).

- 1단계 통합형: PhenologyAnalysis (생육 단계 + 작물 분류 + 추가 시즌)
- 2단계 파이프라인: SeasonList (시즌 추출) -> SeasonCrops (시즌별 작물, 고정 목록)
"""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class Phenology(BaseModel):
    sos: Optional[str] = Field(description="생육 시작일 YYYY-MM-DD, 판단 불가면 null")
    mos: Optional[str] = Field(description="생육 최성기(피크)일 YYYY-MM-DD, 판단 불가면 null")
    eos: Optional[str] = Field(description="생육 종료일 YYYY-MM-DD, 판단 불가면 null")
    reasoning: str = Field(description="세 날짜를 판단한 시계열 패턴 근거")

    @model_validator(mode="after")
    def _check_dates(self):
        parsed = {}
        for k in ("sos", "mos", "eos"):
            v = getattr(self, k)
            if v is not None:
                parsed[k] = date.fromisoformat(v)  # 형식 오류면 ValueError -> ValidationError
        order = [parsed[k] for k in ("sos", "mos", "eos") if k in parsed]
        if order != sorted(order):
            raise ValueError("날짜 순서는 sos <= mos <= eos 여야 합니다.")
        return self


class CropCandidate(BaseModel):
    crop_name: str = Field(description="작물 이름 (한국어, 예: 콩, 벼, 마늘, 양파, 배추)")
    probability: float = Field(description="확률(%) 0~100. 모든 후보의 합은 100")


class CropClassification(BaseModel):
    candidates: list[CropCandidate] = Field(description="확률 높은 순 상위 후보 작물")
    classification_reasoning: str = Field(description="작물 추정 근거")

    @model_validator(mode="after")
    def _normalize(self):
        """합계를 100 으로 정규화하고 확률 내림차순 정렬 (LLM 의 반올림 오차 보정)."""
        if not self.candidates:
            raise ValueError("후보 작물이 비어 있습니다.")
        total = sum(max(c.probability, 0.0) for c in self.candidates)
        if total <= 0:
            raise ValueError("확률 합이 0 입니다.")
        for c in self.candidates:
            c.probability = round(max(c.probability, 0.0) * 100 / total, 1)
        self.candidates.sort(key=lambda c: -c.probability)
        return self


class ExtraSeason(BaseModel):
    """주 시즌 외에 관측 기간 안에 보이는 다른 생육 시즌 (이모작, 월동 작물 + 여름 작물 등)."""
    crop_name: str = Field(description="이 시즌의 작물 이름 (한국어)")
    sos: Optional[str] = Field(description="이 시즌 시작일 YYYY-MM-DD 또는 null")
    mos: Optional[str] = Field(description="이 시즌 최성기 YYYY-MM-DD 또는 null")
    eos: Optional[str] = Field(description="이 시즌 종료일 YYYY-MM-DD 또는 null")
    note: str = Field(description="이 시즌 판단 근거(짧게)")

    @model_validator(mode="after")
    def _check_dates(self):
        ds = [date.fromisoformat(v) for v in (self.sos, self.mos, self.eos) if v is not None]
        if ds != sorted(ds):
            raise ValueError("날짜 순서는 sos <= mos <= eos 여야 합니다.")
        return self


class PhenologyAnalysis(BaseModel):
    """LLM 이 반환하는 최상위 객체. phenology/crop_classification 은 주 시즌 기준,
    그 밖의 시즌이 뚜렷하면 additional_seasons 에 담는다 (시즌이 하나면 빈 목록)."""
    phenology: Phenology
    crop_classification: CropClassification
    additional_seasons: list[ExtraSeason] = Field(
        description="주 시즌 외에 뚜렷한 다른 생육 시즌들. 하나뿐이면 빈 배열")


# ---- 2단계 파이프라인 스키마 ----
CROP_LIST = ["콩", "벼", "마늘", "양파", "배추", "기타"]
Crop = Literal["콩", "벼", "마늘", "양파", "배추", "기타"]

class Season(BaseModel):
    sos: Optional[str] = Field(description="시즌 시작일 YYYY-MM-DD 또는 null")
    mos: Optional[str] = Field(description="시즌 최성기(곡선 최대)일 YYYY-MM-DD 또는 null")
    eos: Optional[str] = Field(description="시즌 종료일 YYYY-MM-DD 또는 null")
    note: str = Field(description="이 시즌을 판단한 시계열 패턴 근거(짧게)")

    @model_validator(mode="after")
    def _check(self):
        ds = [date.fromisoformat(v) for v in (self.sos, self.mos, self.eos) if v is not None]
        if ds != sorted(ds):
            raise ValueError("날짜 순서는 sos <= mos <= eos 여야 합니다.")
        return self


class SeasonList(BaseModel):
    seasons: list[Season] = Field(description="시간순 생육 시즌들. 뚜렷한 시즌이 없으면 빈 배열")
    reasoning: str = Field(description="시즌 개수와 구분을 어떻게 판단했는지")


class SeasonMin(BaseModel):
    """출력 토큰을 줄인 시즌: 서술(note) 없이 날짜만."""
    sos: Optional[str] = Field(description="시즌 시작일 YYYY-MM-DD 또는 null")
    mos: Optional[str] = Field(description="시즌 최성기(곡선 최대)일 YYYY-MM-DD 또는 null")
    eos: Optional[str] = Field(description="시즌 종료일 YYYY-MM-DD 또는 null")

    @model_validator(mode="after")
    def _check(self):
        ds = [date.fromisoformat(v) for v in (self.sos, self.mos, self.eos) if v is not None]
        if ds != sorted(ds):
            raise ValueError("날짜 순서는 sos <= mos <= eos 여야 합니다.")
        return self


class SeasonListMin(BaseModel):
    seasons: list[SeasonMin] = Field(description="시간순 생육 시즌들. 뚜렷한 시즌이 없으면 빈 배열")


class SeasonCrop(BaseModel):
    season_no: int = Field(description="입력 시즌 목록의 번호(1부터)")
    crop: Crop = Field(description="이 시즌의 작물. 목록: 콩, 벼, 마늘, 양파, 배추, 기타")
    probability: float = Field(description="이 답의 확신도(%) 0~100")
    reason: str = Field(description="근거(짧게)")


class SeasonCrops(BaseModel):
    crops: list[SeasonCrop] = Field(description="입력된 모든 시즌에 대해 시즌당 하나씩")
