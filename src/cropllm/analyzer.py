"""LLM(Gemini 또는 Anthropic Claude) 로 생육 단계(SOS/MOS/EOS) + 작물 분류.

    from cropphen import load_obs          # 루트에서 pip install -e .
    from cropllm import LLMPhenologyAnalyzer
    obs = load_obs("ps", fields_from="data/raw/cleaned_soy_geojson")
    result = LLMPhenologyAnalyzer().analyze(obs, "충남_천안시:F007", year=2026)
    print(result.phenology.sos, result.crop_classification.candidates)

.env (프로젝트 루트 .env, configs/paths.py 의 ENV_FILE):
  LLM_PROVIDER=gemini | anthropic     GEMINI_API_KEY / ANTHROPIC_API_KEY     CROPPHEN_LLM_MODEL
생성자 인자(provider=, model=)가 .env 보다 우선.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import os
from pathlib import Path

import pandas as pd

from .formatter import format_field_series, region_text
from .prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_FUSION, SYSTEM_PROMPT_S2
from .schemas import PhenologyAnalysis

DEFAULT_MODELS = {"anthropic": "claude-opus-5-5", "gemini": "gemini-2.5-pro"}  # 기본값일 뿐, .env 의 CROPPHEN_LLM_MODEL 로 덮어씀
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}

def _load_env() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return
    # 우선순위: 프로젝트 루트 .env (configs/paths.py 의 ENV_FILE) -> 현재 폴더 계통
    for f in (PATHS.ENV_FILE,):
        if f.is_file():
            load_dotenv(f, override=False)
    load_dotenv(find_dotenv(usecwd=True), override=False)


class LLMPhenologyAnalyzer:
    """LLM_PROVIDER(gemini | anthropic) 에 따라 호출만 갈아끼운다. 스키마·프롬프트·포맷터는 공통."""

    use_region = True  # 클래스 기본값 (dry-run 처럼 __init__ 없이 build_prompt 만 쓸 때도 동작)

    def __init__(self, provider: str | None = None, model: str | None = None,
                 max_tokens: int = 8192, client=None, use_region: bool = True, sensor: str = "ps",
                 effort: str | None = None):
        _load_env()
        self.use_region = use_region
        self.system_prompt = {"s2": SYSTEM_PROMPT_S2, "fusion": SYSTEM_PROMPT_FUSION}.get(sensor, SYSTEM_PROMPT)  # sensor: ps | s2 | fusion
        self.provider = (provider or os.environ.get("LLM_PROVIDER", "anthropic")).strip().lower()
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(f"LLM_PROVIDER 는 {list(DEFAULT_MODELS)} 중 하나여야 합니다 (현재: {self.provider!r}).")
        self.model = model or os.environ.get("CROPPHEN_LLM_MODEL") or DEFAULT_MODELS[self.provider]
        self.max_tokens = max_tokens
        self.effort = effort   # Anthropic 만: low | medium | high | xhigh | max (None 이면 모델 기본값). 사고 토큰량이 달라진다
        if effort and self.provider != "anthropic":
            raise ValueError("effort 는 anthropic provider 에서만 지원합니다")
        self.client = client or self._make_client()

    def _make_client(self):
        key_name = KEY_ENV[self.provider]
        key = os.environ.get(key_name)
        if not key:
            raise RuntimeError(f"{key_name} 가 비어 있습니다. .env 에 {key_name}=... 를 넣고 저장하세요.")
        if self.provider == "gemini":
            from google import genai  # 지연 import: 쓰는 provider 의 SDK 만 있으면 된다
            from google.genai import types
            # system_instruction 은 기본(v1)에서 400 이라 v1beta 사용
            return genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1beta"))
        import anthropic
        return anthropic.Anthropic(api_key=key)

    def build_prompt(self, obs: dict[str, pd.DataFrame], field_id: str, year: int | None = None) -> str:
        csv, info = format_field_series(obs, field_id, year)
        region = region_text(field_id) if self.use_region else ""
        return (f"필지: {field_id}\n" + (region + "\n" if region else "") + f"연도: {year if year else '전체'}\n"
                f"관측 {info['n_dates']}일치, {info['first']} ~ {info['last']}, 최대 관측 공백 {info['max_gap_days']}일\n\n"
                f"```csv\n{csv}\n```\n\n위 시계열로 생육 단계와 작물을 판단하세요.")

    def _log_usage(self, tin: int, tout: int, think: int) -> None:
        """호출마다 토큰 기록. tout = 눈에 보이는 출력, think = 사고 토큰 (둘 다 출력 단가로 청구). usage 는 누적 합계."""
        if not hasattr(self, "usage"):
            self.usage = dict(calls=0, input=0, output=0, thinking=0)
        self.last_usage = dict(input=tin, output=tout, thinking=think)   # 직전 호출 (필지별 기록용)
        self.usage["calls"] += 1
        self.usage["input"] += tin
        self.usage["output"] += tout
        self.usage["thinking"] += think
        print(f"  [tokens] {self.provider}:{self.model} in={tin} out={tout} think={think}")

    def usage_summary(self) -> str:
        u = getattr(self, "usage", None)
        if not u:
            return "토큰 기록 없음"
        return f"{self.provider}:{self.model} 호출 {u['calls']}회, 입력 {u['input']:,} / 출력 {u['output']:,} / 사고 {u['thinking']:,} 토큰 (출력 청구 = 출력 + 사고)"

    def analyze(self, obs: dict[str, pd.DataFrame], field_id: str, year: int | None = None) -> PhenologyAnalysis:
        """obs 는 cropphen.load_obs() 반환값(단계 -> DataFrame[field_id, date, value]) 그대로."""
        prompt = self.build_prompt(obs, field_id, year)
        if self.provider == "gemini":
            return self._call_gemini(prompt)
        return self._call_anthropic(prompt)

    def call(self, prompt: str, schema, system: str):
        """임의 스키마/시스템 프롬프트로 호출 (2단계 파이프라인용). analyze() 와 같은 provider 분기."""
        return (self._call_gemini if self.provider == "gemini" else self._call_anthropic)(prompt, schema, system)

    def _call_anthropic(self, prompt: str, schema=PhenologyAnalysis, system: str | None = None):
        resp = self.client.messages.parse(
            model=self.model, max_tokens=self.max_tokens, system=system or self.system_prompt,
            messages=[{"role": "user", "content": prompt}], output_format=schema,
            **({"output_config": {"effort": self.effort}} if self.effort else {}),
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"LLM 이 응답을 거부했습니다: {resp.stop_details}")
        u = resp.usage  # output_tokens 는 사고 토큰을 포함해 청구된다 -> 눈에 보이는 출력과 사고로 나눠 기록
        think = getattr(getattr(u, "output_tokens_details", None), "thinking_tokens", 0) or 0
        self._log_usage(u.input_tokens, u.output_tokens - think, think)
        if resp.parsed_output is None:
            raise RuntimeError(f"구조화 응답 파싱 실패 (stop_reason={resp.stop_reason})")
        return resp.parsed_output

    def _call_gemini(self, prompt: str, schema=PhenologyAnalysis, system: str | None = None):
        from google.genai import types
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system or self.system_prompt, response_mime_type="application/json",
                response_schema=schema, max_output_tokens=self.max_tokens),
        )
        m = resp.usage_metadata
        if m is not None:  # 사고 토큰(thoughts)은 출력 요금으로 청구된다
            self._log_usage(m.prompt_token_count or 0, m.candidates_token_count or 0, m.thoughts_token_count or 0)
        if not resp.text:
            raise RuntimeError(f"Gemini 응답이 비었습니다 (차단/토큰 부족 가능): {resp.prompt_feedback or resp.candidates}")
        return schema.model_validate_json(resp.text)  # 날짜 순서·확률 정규화 검증 포함

    def analyze_many(self, obs: dict[str, pd.DataFrame], field_ids, year: int | None = None) -> pd.DataFrame:
        """여러 필지 -> 요약 표 (run_fields 결과와 비교하기 쉬운 컬럼명)."""
        rows = []
        for fid in field_ids:
            try:
                r = self.analyze(obs, fid, year)
                top = r.crop_classification.candidates[0]
                rows.append(dict(field=fid, SOS=r.phenology.sos, Peak=r.phenology.mos, EOS=r.phenology.eos,
                                 crop=top.crop_name, crop_prob=top.probability))
            except Exception as e:  # 필지 하나의 실패가 전체를 막지 않도록
                rows.append(dict(field=fid, SOS=f"실패: {e}"))
        return pd.DataFrame(rows)
