# outputs/ 안내

이 폴더에는 실험별 **리포트(.md)와 대표 그림**이 있습니다. 각 리포트가 **어떤 데이터로 어떤 실험을 했고 결과가 무엇인지**를 아래에 간단히 적었습니다.

- 숫자는 리포트와 `docs/experiments/*.md`에서 옮겼고 새로 계산하지 않았습니다.
- 전체 실험 지도는 [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md), 상세는 `docs/experiments/01~04`에 있습니다.

## 포함된 파일

| 위치 | 내용 | 실험 |
|---|---|---|
| `experiments/skysat_grid_analysis/` | `report.md`, `report_neighbor.md`, `report_stability.md`, 그림 5장 | A1·A2·A5 |
| `experiments/real_satellite_validation/` | `report_real_validation.md` | A3 |
| `experiments/timeseries_validation/` | `report_timeseries.md`, `report_median_position.md`, 그림 4장 | A4·A5 |
| `experiments/crop5_stats/` | `report_crop5.md` | B1 |
| `sentinel2/` | `report_pixelmatch.md`, `report/report_gdd_time_axis.md` | B2·B3 |

---

## 필지 대표값 추출 (experiments/)

질문은 "위성 영상에서 필지 하나의 값을 뽑을 때 어떤 셀을 어떻게 집계해야 하는가"입니다. 비교한 방식은 mean, median, weighted(셀 점유율 가중), weighted_50 등입니다.

### skysat_grid_analysis (A1·A2·A5)
- **데이터**: 안성 서운 FarmMap 2026 필지 60개와 SkySat 0.5m 영상.
- **실험**: SkySat을 정답으로 삼고 3, 10, 20, 30m 격자를 만들어 필지가 혼합 셀에 얼마나 놓이는지 계산했습니다. 주변 경작지 영향(A2)과 median이 뽑는 셀 위치의 안정성(A5)도 봤습니다.
- **결과**: 10m에서 필지 면적의 약 59%, 3m에서 약 19%가 혼합 셀이었습니다. 20m와 30m는 100%였습니다. 작은 필지일수록 혼합 셀 의존이 컸습니다.
- **한계**: 안성 한 곳, 60필지입니다.

### real_satellite_validation (A3)
- **데이터**: SkySat 촬영일 ±2일 안의 S2(10필지)와 PlanetScope(59필지).
- **실험**: 실제 영상에서 mean, median, weighted의 오차를 SkySat과 비교했습니다.
- **결과**: 센서 간 기울기를 보정하면 기법 간 차이가 사라졌습니다(ubRMSE 0.85, 1.06, 1.16이 0.49, 0.47, 0.49로 바뀜). 우열은 확정하지 못했습니다.

### timeseries_validation (A4·A5)
- **데이터**: 안성 204필지의 PlanetScope·S2 NDVI 시계열, S2 전체 7,383필지의 논/밭 라벨.
- **실험**: 기법 7종의 시계열 거칠기, PS와 S2의 일치도, XGBoost 분류 성능을 비교했습니다.
- **결과**: 시계열 거칠기는 같았습니다. 6종 분류의 macro-F1은 mean 0.432, median 0.444, weighted 0.467, weighted_50 0.477로, 가중 계열이 mean보다 +0.04~0.05 높았습니다. 논/밭 2분류는 차이가 없었습니다(AUC 0.942~0.945).

### crop5_stats (B1)
- **데이터**: 5작물(벼, 콩, 양파, 배추, 마늘) 5,549필지의 S2 필지 통계(NDVI 평균·중앙값·분포, 20m NDRE).
- **실험**: 2주 간격 29구간으로 모아 XGBoost로 5작물을 분류했습니다. 층화 5-fold를 3회 반복했습니다.
- **결과**: 정확도 94.9%, macro-F1 0.935. median과 mean은 차이가 없었고, 분포 통계(std, p25, p75)를 더하면 +0.013이었습니다. 가장 큰 혼동은 벼와 콩이었습니다.

---

## 작물 분류 (sentinel2/)

- **공통 데이터**: 31개 시군 5,549필지의 S2 L2A 시계열(2025-10-01~2026-10-31).
- **공통 주의**: 작물이 지역에 거의 고정돼 있어서 무작위 5-fold 점수는 지역을 맞힌 효과가 섞여 있습니다. 지역 단위 검증(LORO)에서는 0.30 안팎으로 떨어집니다.

### report_pixelmatch.md (B2, 픽셀 매칭 전략 10종)
- **데이터**: 지수 10종(NDVI, EVI, NDRE, MCARI, LSWI, PSRI, EBI, BSI, NDSVI, NDRI) × 15일 구간 26개 = 260피처, 5,546필지.
- **실험**: 필지에서 픽셀을 고르고 집계하는 10가지 방식(full, center, area, pcs1, pcs3, iqm_center, iqm_full, median_center, median_full, wmedian_area)을 XGBoost로 비교했습니다.
- **결과**: 5-fold macro-F1이 0.9650(pcs1)에서 0.9723(iqm_full) 사이였습니다. 1~6위는 0.002 안쪽이라 순위를 확정할 수 없고, 대표점 1개(pcs1)만 일관되게 나빴습니다. 지역 단위는 10종 모두 0.30 안팎이었습니다.

### report/report_gdd_time_axis.md (B3, GDD 시간축)
- **데이터**: 기상청 AWS 일자료로 계산한 GDD(기준 10℃, 5℃)와 S2 시계열.
- **실험**: 달력 15일 구간 대신 누적 GDD를 시간축으로 썼을 때 처음 보는 지역에 더 잘 맞는지 비교했습니다.
- **결과**: LORO macro-F1이 달력 0.302, GDD10 0.183, GDD5 0.245였습니다. GDD 구간이 비는 패턴이 지역 지문으로 쓰인 것이 원인이었습니다. 다만 평가 가능한 작물이 벼와 콩뿐이고 데이터가 치우쳐 있어서 **GDD가 나쁘다는 결론은 아니고 보류**입니다.
