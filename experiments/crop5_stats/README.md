# crop5_stats — B1 5작물 통계 분류

기존 S2 필지 통계로 5작물(벼, 콩, 양파, 배추, 마늘)을 분류할 수 있는지 확인한 실험입니다.

- **입력**: `data/interim/sentinel2/data_stats/all_stats_{10,20,60}m.csv` (NDVI 평균·중앙값·분포, 20m NDRE). 경로는 `configs/paths.py`의 `S2_DATA_STATS`입니다.
- **방법**: 2주 간격 29구간으로 모으고 필지 안에서 선형 보간한 뒤 XGBoost(250트리, 깊이 4)로 층화 5-fold를 3회 반복합니다.
- **결과**: 정확도 94.9%, macro-F1 0.935(median + std + p25 + p75). median과 mean은 차이가 없었고, 분포 통계를 더하면 +0.013이었습니다.

| 파일 (`src/`) | 설명 |
|---|---|
| `c1_xgb_stats.py` | 피처 구성별 XGBoost 분류와 성능 비교 |
| `c2_importance.py` | 작물별 중요 특징 (SHAP) |
| `c3_confusion.py` | 검증 fold 예측으로 작물별 정답 수와 혼동행렬 |

- **결과 위치**: `outputs/experiments/crop5_stats/` (`report_crop5.md`, `output/`, `figures/`)
- **실행**: 프로젝트 루트에서 `python experiments/crop5_stats/src/c1_xgb_stats.py`
