# timeseries_validation — A4·A5 시계열에서 대표값 기법 비교

필지 대표값 기법 7종(mean, median, trimmed, weighted, weighted_50, fixed50, simfix)을 시계열에서 비교한 실험입니다. 정답(SkySat)이 없어서 **시간 일관성**, **PlanetScope–S2 일치도**, **분류 성능**으로 평가합니다.

- **데이터**: 안성 204필지(면적 3분위)의 PlanetScope·S2 NDVI 시계열, FarmMap 안성 전체 7,383필지(논/밭 등 6종 라벨).
- **결과**: 시계열 거칠기는 같았습니다. 6종 macro-F1은 mean 0.432, median 0.444, weighted 0.467, weighted_50 0.477이었습니다. 논/밭 2분류는 기법 간 차이가 없었습니다.

## src/ (번호 순서대로 실행)

| 파일 | 설명 |
|---|---|
| `t2_select.py` | 204필지 선정과 S2 맑은 날짜 ±1일 PS 촬영 목록 (다운로드 없음) |
| `tslib.py` | 대표값 7종 공용 함수 |
| `t4_extract.py` | 204필지 × (PS 촬영, S2 날짜) NDVI에서 대표값 7종 추출 |
| `t5_metrics.py` | 시간 일관성, 센서 일치도 지표 |
| `t6_xgb.py` | 204필지 XGBoost 5-fold (기법별 논/밭 분류) |
| `t7_extract_all.py`, `t8_xgb_all.py` | 안성 전체 7,383필지 S2 14일 시계열 추출, XGBoost 5-fold × 3 |
| `t9_extract_dfilt.py`, `t10_xgb_dfilt.py` | 셀 단위 Δ분포 제외(dfilt) 추출과 비교 |
| `t11_position_over_time.py`, `t12_position_over_time_s2.py` | median·mean·weighted가 가리키는 셀 위치의 시간 변화 (PS 3m, S2 10m) |

- **결과 위치**: `outputs/experiments/timeseries_validation/` (`report_timeseries.md`, `report_median_position.md`, `figures/`, `output/`)
- **주의**: 다운로드가 필요한 단계가 있어서 중간 산출물 없이는 처음부터 다시 돌릴 수 없습니다.
