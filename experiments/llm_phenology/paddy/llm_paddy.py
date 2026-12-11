"""논/밭 LLM 분류 (Haiku 1회 호출, 라벨·year_season·crop 열 미사용). 사용: python llm_paddy.py [--run]  (기본은 프롬프트만 출력, 호출 없음)"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, json
from typing import Literal
import pandas as pd
from pydantic import BaseModel, Field
sys.path.insert(0, str(PATHS.CROPLLM_PARENT))
from prep_xgb import load, OUT
from cropllm.analyzer import LLMPhenologyAnalyzer

REGION = {"해남": "지역: 전남 해남군. 남서부 해안, 육지부에서 가장 온난.",
          "안성": "지역: 경기 안성시. 중부 내륙, 겨울 추위가 있고 여름 고온다습."}
SYSTEM = ("당신은 Sentinel-2 시계열로 필지가 논(벼 등 담수 재배)인지 밭인지 판별하는 원격탐사 전문가입니다. "
          "논은 모내기 전후(대략 5월 하순~6월)에 물이 대어져 근적외·단파적외 반사율과 수분 지수가 특징적으로 변합니다. "
          "시계열만 근거로 판단하고, 확신이 낮으면 confidence 를 낮게 주세요.")
COLS = ["ndvi", "ndre", "ndmi", "mndwi", "B08", "B11"]

class Out(BaseModel):
    answer: Literal["논", "밭"]
    confidence: int = Field(ge=0, le=100, description="논/밭 판단에 대한 확신도(0~100)")
    reason: str = Field(description="한두 문장")

def prompt(s, key):
    g = s[s.key == key].groupby("date")[COLS].mean().sort_index()
    csv = "date," + ",".join(COLS) + "\n" + "\n".join(d.strftime("%Y-%m-%d") + "," + ",".join(f"{v:.3f}" for v in r) for d, r in g.iterrows())
    reg = REGION["해남" if key.startswith("해남") else "안성"]
    return f"{reg}\n연도: 2026 (5~10월 관측, 유효 {len(g)}일)\n\n```csv\n{csv}\n```\n\n이 필지는 논입니까, 밭입니까?"

if __name__ == "__main__":
    meta, s = load()
    test = pd.read_csv(OUT / "test100.csv", encoding="utf-8-sig")
    keys = list(test.key)
    P = {k: prompt(s, k) for k in keys}
    n_chars = sum(len(p) for p in P.values()) / len(P)
    print(P[keys[0]][:900]); print("...\n평균 프롬프트 글자수", int(n_chars), "| 토큰 추정(한글 섞인 CSV, 글자/2.2) ≈", int(n_chars / 2.2 + 200))
    if "--run" in sys.argv:
        an = LLMPhenologyAnalyzer(provider="anthropic", model="claude-haiku-5-5", max_tokens=1024)
        rows = []
        for k, lab in zip(test.key, test.label):
            try:
                r = an.call(P[k], Out, SYSTEM); rows.append(dict(key=k, label=lab, llm_pred=r.answer, llm_conf=r.confidence, reason=r.reason, **an.last_usage))
            except Exception as e:
                rows.append(dict(key=k, label=lab, llm_pred=None, reason=str(e)[:100]))
        d = pd.DataFrame(rows); d.to_csv(OUT / "llm_test100.csv", index=False, encoding="utf-8-sig")
        ok = d.llm_pred == d.label; print("LLM 정확도", ok.mean(), "| 논", ok[d.label == "논"].mean(), "| 밭", ok[d.label == "밭"].mean())
        print(an.usage_summary())
