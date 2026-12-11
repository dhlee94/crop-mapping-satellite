# INVENTORY

이 저장소에 있는 코드와 문서가 무엇인지 폴더별로 정리한 목록입니다. 각 파일의 설명은 파일 첫머리의 docstring을 옮겼습니다. 코드를 실행하지는 않았습니다.

## 0. 한눈에 보기

| 폴더 | 역할 |
|---|---|
| `src/` | 라이브러리 4종: `s2fields`, `cropphen`, `cropllm`, `kma_weather` |
| `experiments/` | 실험 코드와 실행 스크립트 (11개 폴더) |
| `configs/` | 경로 설정. `paths.py`가 모든 입출력 경로의 단일 출처 |
| `tests/` | 테스트 (`kma_weather` 파이프라인 1개) |
| `docs/` | 실험 정리: `EXPERIMENTS.md`(전체 지도), `experiments/01~04` |
| `outputs/` | 리포트와 대표 그림. 설명은 `outputs/README.md` |

데이터(`data/`)와 대용량 결과물은 `.gitignore`에 들어 있어 저장소에 없습니다.

## 1. 데이터 흐름

```
필지 geojson ─► [s2fields] Sentinel-2 필지 통계 / 픽셀 매칭 ─► [experiments/crop5_stats, sentinel2, feature_analysis] 작물 분류·시간축·피처 중요도
            └► [PlanetScope 융합 시계열] ─► [cropphen] SOS/Peak/EOS ─► [cropllm] LLM 생육 단계·작물 판정
기상청 AWS ─► [kma_weather] GDD ─────────────► experiments/sentinel2 (GDD 시간축)
FarmMap 2025·2026 ─► experiments/farmmap (논/밭 분류) ─► experiments/llm_phenology/paddy (XGBoost vs LLM)
SkySat / S2 / PlanetScope ─► experiments/skysat_grid_analysis, real_satellite_validation, timeseries_validation (필지 대표값 검증)
```

## 2. src/ — 라이브러리

### s2fields
Sentinel-2 필지 통계 수집과 작물 분류.

| 파일 | 설명 |
|---|---|
| `stac.py` | S2 L2A 다운로드 + 필지 통계 (Microsoft Planetary Computer STAC, 계정·키 불필요) |
| `gee.py` | 같은 작업의 Google Earth Engine 버전 |
| `pixelmatch.py` | 필지-픽셀 매칭 전략 × 분광지수 10종을 S2 L2A에서 추출 |
| `common.py` | stac·gee 공유: geojson 읽기, CSV 쓰기, 공통 CLI 인자, 지역별 실행 루프 |
| `classification/features.py` | 필지 통계 → 분류용 feature 행렬 |
| `classification/rf_classify.py` | 필지 통계 → 작물 Random Forest 분류 |
| `classification/plotting.py` | 발표용 그림 스크립트가 공유하는 도우미 |

### cropphen
식생지수 시계열 → 생육 단계(SOS / Peak / EOS) 추출. `cropphen` 명령 또는 `python -m cropphen`으로 실행합니다.

| 파일 | 설명 |
|---|---|
| `phenology.py` | 단일 필지 일 단위 시계열 → Peak / SOS / EOS (4-Phase 파이프라인) |
| `loader.py` | 시계열 CSV 읽기, 일 단위 보간, 지수 값 범위 보정 |
| `pipeline.py` | 필지 일괄 실행, 결과 표와 quality 점수 |
| `report.py` | 필지별 곡선, 지역별 요약, 지역 비교 그래프 |
| `cli.py`, `__main__.py` | 명령줄 진입점 |

### cropllm
식생지수 시계열 → LLM(Gemini 또는 Claude) → 생육 단계와 작물 분류.

| 파일 | 설명 |
|---|---|
| `analyzer.py` | LLM 호출로 SOS/MOS/EOS와 작물 분류 |
| `pipeline.py` | 2단계 파이프라인 실행 (시즌 추출 → 작물 분류) |
| `prompts.py`, `schemas.py`, `formatter.py` | 프롬프트, 출력 스키마(Pydantic), 입력 텍스트 변환 |
| `features.py` | 2단계 변형 D용 "여름 곡선 지표" (코드로 계산, LLM 호출 없음) |
| `data/` | 입력 로더: `s2.py`, `fusion.py`(PlanetScope + S2), `dummy.py` |
| `evaluation/` | 평가: `single.py`, `s2.py`, `two_stage.py`, `common.py` |
| `analysis/` | LLM 없이 쓰는 분석: `separability.py`(콩 vs 벼 구분 변수), `errors.py`(오답 원인), `plots.py` |
| `demo.py` | 한 필지에 돌려 보는 데모 |

### kma_weather
| 파일 | 설명 |
|---|---|
| `kma_raw_fetcher.py` | 기상청 API 허브 ASOS/AWS 원본 수집기 |
| `inspect_raw.py` | 저장된 원본 요약(관측소 수, 연도별 행 수, 결측 비율) |
| `gdd_by_region.py` | 지역(시군)별 GDD 계산. 수집과 분리된 후처리 단계 |
| `cluster_regions.py` | 31개 지역을 GDD·기온으로 Ward 군집화 |

## 3. experiments/ — 실험 코드

| 폴더 | 실험 | 파일 |
|---|---|---|
| `skysat_grid_analysis/` | A1·A2·A5 격자 해상도별 혼합 셀, 주변 영향, median 위치 | `src/`의 `s2_extract_lib`(기존 S2 추출 불러오기), `s4_analyze`, `s4b_exact`(정확한 면적 교차), `s5_visualize`, `s8_sensitivity`, `s9_size_figures`, `s11_neighbor_mix`, `s12_control_select`, `s15_stability`, `s16_median_position`, `config`. `README.md` |
| `real_satellite_validation/` | A3 실제 S2·PS 영상에서 대표값 기법 비교 | `src/`의 `s1_match`(촬영일 매칭), `s3_extract`, `s4_evaluate`, `s5_diagnostics`, `s6_calibrated`(기울기 보정), `s8_heterogeneity`, `s10_harvest_filter`, `s11_ext_eval`, `config`. `README.md` |
| `timeseries_validation/` | A4·A5 시계열에서 기법 7종 비교 | `src/`의 `t2_select`, `t4_extract`, `t5_metrics`, `t6_xgb`, `t7_extract_all`, `t8_xgb_all`, `t9_extract_dfilt`, `t10_xgb_dfilt`, `t11`·`t12_position_over_time*`, `tslib` |
| `crop5_stats/` | B1 5작물 분류 | `src/c1_xgb_stats.py`(분류), `c2_importance.py`(작물별 중요 특징), `c3_confusion.py`(혼동행렬) |
| `sentinel2/` | B2·B3 작물 분류 비교, GDD 시간축 | 아래 표 |
| `feature_analysis/` | B4 피처 중요도 | `boruta_xgb.py`, `treeshap.py`, `ablation.py`, `groups.py`, `data.py`, `plots.py`, `run_all.py`(전체 실행) |
| `farmmap/` | C1 논/밭 2025 vs 2026 | 아래 표 |
| `llm_phenology/` | D1 LLM 판정, C2 논/밭 LLM 비교 | `main.py`(진입점), `paddy/`의 `prep_xgb.py`, `llm_paddy.py`, `jul_oct.py`, `docs/`의 `EVAL.md`(14차 기록), `CROPS.md`, `PADDY.md`, `PROMPT.md`, `SCHEMA.md`, `crop_classification_guide.md`. `README.md` |
| `kma_weather/` | GDD 그림 | `plot_gdd.py`(지역별 GDD 덤벨 차트), `plot_gdd_time.py`(누적 GDD 시간축) |
| `rice_analysis/` | 벼 1단계 데이터 점검 | `step1_inventory.py`. 후속 단계 없음 |
| `runners/` | 실행 래퍼 | `crop_phenology/`(`main.py`, `run.ps1`, `run.sh`), `sentinel2/`(`run_all.ps1`) |

### experiments/sentinel2
| 위치 | 파일 | 설명 |
|---|---|---|
| `scripts/` | `compare_models.py` | 모델 7종 × {5작물, 벼/비벼} × {필지 5-fold, 지역 단위} |
| | `binary_classify.py`, `region_cv.py` | 벼 vs 비벼 이진 분류, 지역 단위 검증(leave-one-region-out) |
| | `crop_strategy_experiment.py` | 작물별 필지-픽셀 매칭 전략 비교 |
| | `xgb_strategy_compare.py`, `xgb_strategy_dist.py` | B2 전략별 XGBoost 비교, 분포 통계(std, q25, q75) 추가 비교 |
| | `xgb_gdd_axis.py`, `xgb_gdd_common.py`, `xgb_gdd_addon.py`, `xgb_gdd_split.py` | B3 달력 vs GDD 시간축, 공통 구간 GDD, GDD 추가 피처, 정해진 지역 분할 |
| | `xgb_gdd_samecrop.py`, `xgb_gdd_samecrop_models.py`, `xgb_gdd_group.py` | 같은 작물 지역끼리 분할(XGBoost / LogReg·RF), 기후 권역 홀드아웃 |
| | `make_concept_figure.py`, `make_report_figures.py` | 리포트·발표용 그림 |
| `plots/` | `plot_data_overview`, `plot_input_pipeline`, `plot_cv_schemes`, `plot_main_results`, `plot_region_acc`, `plot_model_comparison`, `plot_importance`, `plot_limitations`, `plot_inputs` | 발표 슬라이드용 그림 (파일 이름의 번호가 슬라이드 번호와 대응) |

### experiments/farmmap
`run/`에는 S2 추출 셸 스크립트 5개(`run_extract*.sh`, `run_janapr_*.sh`)가 있고, `scripts/`는 다음과 같습니다.

| 구분 | 파일 | 설명 |
|---|---|---|
| 준비 | `prep_farmmap.py`, `prep_other_classes.py`, `prep_anseong_changed.py`, `make_field_csv.py` | 분석 대상 필지 정리, 논/밭 외 클래스 AOI, 안성 변경 필지, 필지별 CSV |
| 분류 실험 | `reverse_kfold.py`, `matched_kfold.py`, `matched_kfold_v2.py`, `plain_kfold.py`, `plain_kfold_all.py`, `run_anseong_all.py` | 리버스 5-fold, 관측 수 맞춤(v1/v2), 일반 5-fold, 안성 전체 |
| 원인 분리 | `label_swap.py`, `undersample_swap.py` | 영상 고정 라벨 교체 2×2, 언더샘플링 2×2 |
| 오분류 분석 | `extract_wrong.py`, `wrong_profile.py`, `haenam_changed_check.py`, `class_stats.py`, `water_indices.py`, `pca_plot.py` | 일관되게 틀리는 필지, 해남 라벨 정정 확인, 클래스 분포, 물 지수 분리도, PCA |
| 그림·발표 | `fig_*.py`, `plot_coverage.py`, `anseong_changed_curves_status.py`, `build_pptx.py` | 그림과 발표 자료(.pptx) 생성 |

## 4. 문서

| 파일 | 내용 |
|---|---|
| `README.md` | 프로젝트 소개, 설치 |
| `docs/EXPERIMENTS.md` | 실험 전체 지도 (질문, 데이터, 결론 한 줄) |
| `docs/experiments/01_extraction_methods.md` | 필지 대표값 추출 (A1~A5) |
| `docs/experiments/02_crop_classification_s2.md` | 작물 분류 (B1~B4) |
| `docs/experiments/03_farmmap_paddy_upland.md` | 논/밭 분류 (C1·C2) |
| `docs/experiments/04_llm_phenology.md` | LLM 판정 (D1) |
| `outputs/README.md` | outputs 폴더 안내 |
| `outputs/**/report*.md` | 실험별 원본 리포트 |

## 5. 알아둘 것

- **경로**: 코드는 `configs/paths.py`의 경로를 씁니다. 데이터는 `data/` 아래에 두거나 환경변수로 위치를 지정합니다.
- **설정 파일**: `pyproject.toml`(extras: `stac`, `gee`, `ml`, `llm`, `dev`), `.env.example`(API 키 자리), `.gitignore`.
- **비밀 정보**: `.env`는 저장소에 올리지 않습니다.
- **실행 결과가 없는 실험**: `crop5_stats`, `sentinel2`, `feature_analysis`, `farmmap`, `llm_phenology`의 결과 CSV·그림은 저장소에 없습니다. 요약은 `docs/experiments/`에 있습니다.
