"""한 필지에 통합형 분석(LLMPhenologyAnalyzer)을 돌려 보는 함수."""
from __future__ import annotations

from .analyzer import LLMPhenologyAnalyzer
from .data.dummy import dummy_obs


def run_demo(field: str | None = None, year: int = 2026, data_crop: str = "콩", csv: str | None = None,
             dummy: bool = False, dry_run: bool = False, compare: bool = False,
             provider: str | None = None, model: str | None = None):
    """-> PhenologyAnalysis (dry_run 이면 프롬프트 문자열). 호출 비용이 발생하므로 먼저 dry_run=True 로 확인할 것."""
    if dummy:
        obs = dummy_obs(year)
    else:
        try:
            from cropphen import load_obs
            obs = load_obs("ps", csv=csv, data_crop=data_crop)
        except (FileNotFoundError, ImportError) as e:
            print(f"샘플 csv 를 못 읽어 더미 데이터를 사용합니다 ({e})")
            obs = dummy_obs(year)
    sos = obs["sos"]
    field = field or sos[sos["date"].dt.year == year].groupby("field_id").size().idxmax()

    if dry_run:
        an = LLMPhenologyAnalyzer.__new__(LLMPhenologyAnalyzer)   # 클라이언트 없이 프롬프트만
        prompt = an.build_prompt(obs, field, year)
        print(prompt)
        return prompt

    res = LLMPhenologyAnalyzer(provider=provider, model=model).analyze(obs, field, year)
    print(res.model_dump_json(indent=2))
    if compare:
        from cropphen import run_fields
        df, _ = run_fields({k: v[v["field_id"] == field] for k, v in obs.items()}, year)
        print("\n기존 알고리즘:\n", df[["field", "SOS", "Peak", "EOS"]].to_string(index=False))
    return res
