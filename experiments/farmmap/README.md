# farmmap — C1 논/밭 분류, FarmMap 2025 vs 2026

2026 FarmMap이 2025보다 더 확실한 라벨인지 확인하려고, 연도별로 논/밭 분류 정확도를 비교한 실험입니다.

- **데이터**: 안성 서운 5,466필지, 해남 산이 6,867필지의 Sentinel-2(5~10월). 원본은 `data/raw/farmmap/`, 중간 데이터는 `data/interim/farmmap/`입니다.
- **결과**: 가설은 지지되지 않았습니다. 안성은 모든 설정에서 하락(−0.4~−0.8%p), 해남은 모델에 따라 달랐습니다(+0.05~+0.65%p).

## run/
S2 추출 셸 스크립트입니다: `run_extract.sh`, `run_extract_chg.sh`, `run_extract_other.sh`, `run_janapr_a.sh`, `run_janapr_b.sh`.

## scripts/

| 구분 | 파일 | 설명 |
|---|---|---|
| 준비 | `prep_farmmap.py`, `prep_other_classes.py`, `prep_anseong_changed.py`, `make_field_csv.py` | 분석 대상 필지 정리, 논/밭 외 클래스 AOI, 안성 변경 필지, 필지별 CSV |
| 분류 | `reverse_kfold.py`, `matched_kfold.py`, `matched_kfold_v2.py`, `plain_kfold.py`, `plain_kfold_all.py`, `run_anseong_all.py` | 리버스 5-fold, 관측 수 맞춤(v1, v2는 물 지수·시즌 극값 추가), 일반 5-fold, 안성 전체 |
| 원인 분리 | `label_swap.py`, `undersample_swap.py` | 영상 고정 라벨 교체 2×2, 언더샘플링 2×2 |
| 오분류 분석 | `extract_wrong.py`, `wrong_profile.py`, `haenam_changed_check.py`, `class_stats.py`, `water_indices.py`, `pca_plot.py` | 일관되게 틀리는 필지, 해남 라벨 정정, 클래스 분포, 물 지수 분리도, PCA |
| 그림·발표 | `fig_*.py`, `plot_coverage.py`, `anseong_changed_curves_status.py`, `build_pptx.py` | 그림과 발표 자료(.pptx) 생성 |

- **결과 위치**: `outputs/farmmap/` (`results*/`, `figures/`, `.pptx`). 별도 마크다운 리포트는 없고, 요약은 `docs/experiments/03_farmmap_paddy_upland.md`에 있습니다.
- **논/밭 XGBoost vs LLM 비교(C2)**는 `experiments/llm_phenology/paddy/`에 있습니다.
