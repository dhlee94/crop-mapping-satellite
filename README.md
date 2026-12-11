# 위성 시계열 기반 작물 분석

Sentinel-2 · PlanetScope · SkySat 영상에서 **필지 단위 값을 뽑는 방법**을 검증하고, 그 값으로 **작물 분류·생육 단계 추출**을 하는 코드와 실험 기록입니다.

## 무엇을 할 수 있나

| 기능 | 코드 | 설명 |
|---|---|---|
| 필지 대표값 추출 방식 비교 | `experiments/skysat_grid_analysis`, `real_satellite_validation`, `timeseries_validation` | mean / median / 면적 가중 등을 SkySat 0.5m 정답과 비교, 격자 해상도(3~30m)별 혼합 셀 분석 |
| Sentinel-2 필지 통계 수집 | `src/s2fields` (`s2-stac`, `s2-gee`) | Planetary Computer(STAC) 또는 Earth Engine으로 필지별 밴드·지수 통계 |
| 작물 분류 | `src/s2fields/classification`, `experiments/crop5_stats`, `experiments/sentinel2` | 5작물 XGBoost, 픽셀 매칭 전략 10종, GDD 시간축, 피처 중요도 |
| 논/밭 분류 | `experiments/farmmap`, `experiments/llm_phenology/paddy` | FarmMap 2025 vs 2026 비교, XGBoost vs LLM |
| 생육 단계(SOS/Peak/EOS) 추출 | `src/cropphen` (`cropphen`) | Savitzky-Golay 평활 + 미분 |
| LLM 기반 시즌 추출·작물 판정 | `src/cropllm`, `experiments/llm_phenology` | Claude / Gemini 2단계 파이프라인 |
| 기상(GDD) 계산 | `src/kma_weather` | 기상청 자료로 지역별 누적 GDD |

## 문서

- **[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)** — 실험 전체 지도(질문 → 결과 한 줄)
- `docs/experiments/01~04_*.md` — 주제별 상세(방법, 수치, 한계)
- `outputs/**/report*.md` — 실험별 원본 리포트

## 구조

```
src/            라이브러리 (cropphen, s2fields, cropllm, kma_weather)
experiments/    실험 코드와 실행 스크립트
configs/        경로 설정 (paths.py: 모든 입출력 경로의 단일 출처)
tests/          테스트
docs/           실험 정리
outputs/        리포트와 그림
```

## 설치

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[stac,gee,ml,llm,dev]"                # 필요한 extras 만 골라도 된다
cp .env.example .env                                   # API 키 등 채우기
```

Python 3.12 이상. 원본 영상과 필지 데이터는 포함하지 않았습니다. `configs/paths.py` 의 `data/` 아래에 두거나 환경변수로 위치를 지정합니다.
