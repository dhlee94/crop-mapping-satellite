# llm_phenology

> **위치 안내(2026-12 구조 변경)**: 라이브러리 `cropllm/` 은 `src/cropllm/` 으로, 실행 결과 `results/` 는 `outputs/llm_phenology/` 로 옮겨졌다. 이 폴더에는 `main.py`, `paddy/`, `docs/` 가 있다. 아래 구조도의 `cropllm/`·`results/` 는 그 위치로 읽는다.

위성 식생지수 시계열을 LLM(Gemini / Anthropic)에 넣어 **생육 단계(SOS·MOS·EOS)** 와 **작물 분류**를 구하는 모듈.
입력은 기존 `cropphen` 의 `load_obs()` 반환값과 같은 형식(`{이름: DataFrame[field_id, date, value]}`)이며 원본 코드는 수정하지 않는다.

진입점은 `main.py` 하나이고, 실제 로직은 모두 `cropllm/` 패키지(라이브러리)에 있다.

## 구조
```
main.py                      단일 CLI (서브커맨드). 인자만 받아 cropllm 함수를 호출
cropllm/                     라이브러리 (스크립트 없음, import 전용)
  schemas.py                 Pydantic 출력 스키마 (통합형 + 2단계)                      -> docs/SCHEMA.md
  formatter.py               obs -> 프롬프트용 CSV 텍스트, 지역·기후 힌트                -> docs/PROMPT.md
  prompts.py                 시스템 프롬프트, 1단계/2단계 입력 텍스트 생성 (변형 A/B/C/D)
  analyzer.py                LLMPhenologyAnalyzer: provider(Gemini/Anthropic) 호출, 토큰 로그
  pipeline.py                2단계 파이프라인: run_stage1(시즌 추출) / run_stage2(작물 분류)
  features.py                변형 D 용 여름 곡선 지표 (코드로 계산) + 기준값
  demo.py                    한 필지 통합형 실행
  data/    s2.py fusion.py dummy.py        Sentinel-2 로더, PlanetScope+Sentinel-2 융합, 더미 데이터
  evaluation/  common.py single.py s2.py two_stage.py    평가 (필지 선택, 채점, 호출)    -> docs/EVAL.md
  analysis/    separability.py errors.py plots.py    LLM 호출 없는 분석(콩 vs 벼 구분 변수, 오답 원인), 그림
docs/                        SCHEMA.md, PROMPT.md, EVAL.md (실험 기록, 시간순)
                             CROPS.md  (작물별 결과 정리)   PADDY.md (논/밭 분류 실험, FarmMap)
paddy/                       논/밭 분류 코드 (XGBoost, LLM)와 결과 (test100.csv, results_test100.csv, accuracy.png)  -> docs/PADDY.md
results/                     실행 결과 (csv, json, png) 와 ref_features.json (곡선 지표 기준값 캐시)
```

## 설치
```bash
pip install -e ".[llm]"      # 저장소 루트에서
```
`cropllm`, `cropphen` 은 저장소 루트의 `pip install -e .` 로 함께 설치된다(코드는 `src/`). 설치돼 있지 않아도 `cropllm` 이 import 될 때 `src/` 를 자동으로 잡는다.

## 설정 (`.env`)
저장소 루트의 `.env` 를 읽는다(`configs/paths.py` 의 `ENV_FILE`). 루트의 `.env.example` 을 복사해서 사용.
```
LLM_PROVIDER=gemini            # gemini | anthropic
CROPPHEN_LLM_MODEL=gemini-2.5-pro
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...
```
쓰는 provider 의 키만 채우면 된다. `.env` 는 git 에 올리지 말 것(`.gitignore` 에 포함).

## 사용 (CLI)
호출 비용이 드는 명령은 먼저 `--dry-run` 으로 프롬프트 길이를 확인한다. `--out` 에 파일명만 쓰면 `results/` 에 저장된다.
```bash
python main.py demo --dry-run                                  # 한 필지 통합형 분석 (프롬프트만)
python main.py demo --dummy --provider anthropic --model claude-sonnet-5-5
python main.py eval --models anthropic:claude-sonnet-5-5       # 통합형 모델 비교 (PlanetScope)
python main.py eval-s2 --indices ndvi ndre msavi --dry-run     # 통합형, Sentinel-2 (--fusion: PS+S2)

# 2단계 파이프라인: 1단계(시즌 추출)는 한 번만, 2단계(작물 분류)는 저장된 결과로 반복
python main.py stage1 --indices ndvi ndre msavi --region 전남_해남군 --crops 콩 벼 --per-crop 5 --out stage1_haenam.json
python main.py stage2 --stage1 stage1_haenam.json --variant B D --model anthropic:claude-haiku-5-5 --out stage2_haenam.csv

python main.py plot curves --stage1 stage1_haenam.json --crops 콩 벼 --out season_curves.png
python main.py separability --regions 전남_화순군 경기_연천군 경기_이천시     # LLM 호출 없음
python main.py errors --run a=stage2_x.csv,stage1_x.json b=stage2_y.csv,stage1_y.json   # 2단계 오답 원인 분석 (LLM 호출 없음)
# 관측 공백 표시: --obs-flag col (빈 칸 + obs 열) | --obs-flag zero (obs 열 없이 값 0.000)
python main.py stage1 --indices ndvi ndre msavi --region 전남_해남군 --crops 콩 벼 --per-crop 5 --obs-flag zero --dry-run
python main.py compare-stage1 full=stage1_a.json min=stage1_min.json    # 1단계 결과 비교 (토큰, 시즌 수)
```
각 서브커맨드의 인자는 `python main.py <명령> --help`.

## 사용 (라이브러리)
```python
from cropllm import LLMPhenologyAnalyzer
from cropllm.data.s2 import load_s2_obs
from cropllm.evaluation import two_stage

obs = load_s2_obs(["ndvi", "ndre", "msavi"], fields=["전남_해남군:F001"])
res = LLMPhenologyAnalyzer(provider="anthropic", sensor="s2").analyze(obs, "전남_해남군:F001")   # 통합형
print(res.phenology.sos, res.crop_classification.candidates)

stage1 = two_stage.extract_seasons(["ndvi", "ndre", "msavi"], crops=["콩"], region="전남_해남군", per_crop=5)
df = two_stage.classify_seasons(stage1, variants=["B", "D"])         # 2단계 (싼 모델, 1단계 결과 재사용)
```
`LLMPhenologyAnalyzer` 는 호출마다 `[tokens] in= out= think=` 를 출력하고 `usage_summary()` 로 누적 토큰을 돌려준다.
