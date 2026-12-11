# kma_weather — GDD 그림

기상청 AWS 일자료로 계산한 지역별 GDD를 그림으로 그리는 스크립트입니다. 수집과 계산 코드는 `src/kma_weather/`에 있습니다.

| 파일 | 설명 |
|---|---|
| `plot_gdd.py` | 지역별 생육기(4~10월) GDD(기준 10℃) 2025 → 2026 덤벨 차트 |
| `plot_gdd_time.py` | 누적 GDD를 시간(월)축으로 그린 그림. 2025·2026 두 패널, 지역은 얇은 선, 그룹 평균은 굵은 선 |

- **입력**: `outputs/kma/gdd_by_region.csv`, `gdd_daily_cum.parquet`, `region_groups.csv` (`src/kma_weather/`로 먼저 만들어야 함)
- **출력**: `outputs/kma/gdd_apr_oct_dumbbell.png`, `gdd_cumulative_time.png`
- **순서**: `kma_raw_fetcher.py`(수집) → `gdd_by_region.py`(GDD 계산) → `cluster_regions.py`(권역 군집) → 이 폴더의 그림 스크립트
- GDD를 시간축으로 쓰는 분류 실험은 `experiments/sentinel2/`(B3)에 있습니다.
