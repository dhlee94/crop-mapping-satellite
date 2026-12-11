# rice_analysis — 벼 분석 1단계

벼 필지의 데이터 현황을 점검하는 1단계 스크립트입니다. 후속 단계는 만들지 않았습니다.

- **파일**: `step1_inventory.py`
- **내용**: 지역별 필지 수, S2와 융합(PlanetScope) 시계열의 매칭률, 생육기·가을 관측 수, 2025·2026 비교 가능 구간을 계산합니다.
- **입력**: `data/interim/fusion/regions_벼/timeseries_long.csv`, `matches.csv`
- **출력**: `outputs/rice/step1_region_inventory.csv`, `step1_monthly_coverage_fusion.csv`
