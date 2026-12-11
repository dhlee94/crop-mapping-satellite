"""cropllm: 위성 식생지수 시계열 -> LLM -> 생육 단계(SOS/MOS/EOS) + 작물 분류.

    from cropllm import LLMPhenologyAnalyzer            # 통합형 (한 번 호출로 단계+작물)
    from cropllm.pipeline import run_stage1, run_stage2  # 2단계 파이프라인 (시즌 추출 -> 작물 분류)
    from cropllm.data.s2 import load_s2_obs              # Sentinel-2 입력
    from cropllm.evaluation import two_stage             # 평가 함수들 (CLI 는 experiments/llm_phenology/main.py)

입력은 기존 cropphen 의 load_obs() 와 같은 형식({이름: DataFrame[field_id, date, value]}).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys
from pathlib import Path


def _ensure_cropphen() -> None:
    """설치(pip install -e .)되어 있지 않아도 쓸 수 있게 src/ 경로를 잡아 준다.
    - cropphen 이 없으면 src/ 를 sys.path 에 추가
    - PlanetScope 시계열 폴더: FUSION_OUTPUT_DIR 이 없으면 data/interim/fusion 을 사용"""
    import os
    try:
        import cropphen  # noqa: F401
    except ImportError:
        if PATHS.CROPPHEN_PARENT.is_dir():
            sys.path.insert(0, str(PATHS.CROPPHEN_PARENT))
    if "FUSION_OUTPUT_DIR" not in os.environ and PATHS.FUSION_OUTPUT.is_dir():
        os.environ["FUSION_OUTPUT_DIR"] = str(PATHS.FUSION_OUTPUT)


_ensure_cropphen()

from .analyzer import LLMPhenologyAnalyzer  # noqa: E402
from .schemas import (CROP_LIST, CropClassification, PhenologyAnalysis, SeasonCrops, SeasonList)  # noqa: E402

__all__ = ["LLMPhenologyAnalyzer", "PhenologyAnalysis", "CropClassification", "SeasonList", "SeasonCrops", "CROP_LIST"]
