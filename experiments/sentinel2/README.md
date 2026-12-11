# sentinel2 — B2·B3 작물 분류 비교, GDD 시간축

31개 시군 5,549필지의 Sentinel-2 시계열로 작물 분류를 비교한 실험 모음입니다. 중간 데이터는 `data/interim/sentinel2/pixelmatch*`, 결과는 `outputs/sentinel2/`입니다.

> 작물이 지역에 거의 고정돼 있어서 무작위 5-fold 점수(0.97)는 지역을 맞힌 효과가 섞여 있고, 지역 단위 검증(LORO)에서는 0.30 안팎입니다.

## scripts/

| 실험 | 파일 | 설명 |
|---|---|---|
| 모델 비교 | `compare_models.py`, `binary_classify.py`, `region_cv.py` | 모델 7종 × {5작물, 벼/비벼} × {필지 5-fold, 지역 단위} |
| B2 픽셀 매칭 | `crop_strategy_experiment.py`, `xgb_strategy_compare.py`, `xgb_strategy_dist.py` | 필지-픽셀 매칭 전략 10종 비교, 분포 통계(std, q25, q75) 추가 비교 |
| B3 GDD | `xgb_gdd_axis.py` | 달력 vs GDD 시간축 |
| | `xgb_gdd_common.py` | 모든 지역이 채우는 공통 구간만 쓰는 GDD |
| | `xgb_gdd_addon.py` | 달력 피처에 GDD 피처를 추가 |
| | `xgb_gdd_split.py` | 정해진 지역 분할에서 비교 |
| | `xgb_gdd_samecrop.py`, `xgb_gdd_samecrop_models.py` | 같은 작물(벼·콩)이 있는 지역끼리 분할 (XGBoost / LogReg·RF) |
| | `xgb_gdd_group.py` | 기후 권역 단위 홀드아웃 |
| 그림 | `make_concept_figure.py`, `make_report_figures.py` | 리포트·발표용 그림 |

## plots/
발표 슬라이드용 그림 스크립트입니다. 파일 이름의 번호가 슬라이드 번호와 대응합니다(`plot_data_overview`, `plot_input_pipeline`, `plot_cv_schemes`, `plot_main_results`, `plot_region_acc`, `plot_model_comparison`, `plot_importance`, `plot_limitations`, `plot_inputs`).

## 실행 예
```bash
python experiments/sentinel2/scripts/xgb_strategy_compare.py --skip-region   # 빠른 시험
python experiments/sentinel2/scripts/xgb_gdd_axis.py --region                # 지역 단위 검증 포함
```

- **결과**: B2 5-fold macro-F1 0.9650(pcs1)~0.9723(iqm_full), B3 LORO 달력 0.302 / GDD10 0.183 / GDD5 0.245. 리포트는 `outputs/sentinel2/report_pixelmatch.md`, `outputs/sentinel2/report/report_gdd_time_axis.md`입니다.
