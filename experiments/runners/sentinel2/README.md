# s2fields — Sentinel-2 필지 통계 / 작물 분류

```
pip install -e .[stac,gee,ml]        # 필요한 extras 만 골라도 된다
```

| 기능 | CLI | 모듈 |
|---|---|---|
| Planetary Computer STAC 로 L2A 받기 + 필지 통계 (계정 불필요) | `s2-stac` | `s2fields.stac` |
| Google Earth Engine 으로 받기 + 필지 통계 (`.\run_all.ps1` 이 전 지역 일괄 처리) | `s2-gee` | `s2fields.gee` |
| 필지 feature 생성 → Random Forest 분류 | `s2-rf` | `s2fields.classification` |

```
s2-stac --bbox 126.9 37.4 127.1 37.6 --start 2025-06-01 --end 2025-08-31 --max-cloud 20 --bands B02 B03 B04 B08 --limit 3 --out data
```

결과: `data/<장면ID>/<밴드>.tif`. `--full` 이면 전체 타일을 받는다.

## 경로
기본값(`configs/paths.py`): 필지 통계 `data/interim/sentinel2/data_stats/`(입력), 픽셀 매칭 `data/interim/sentinel2/pixelmatch*/`, 표·그림 `outputs/sentinel2/`. 환경변수 `S2_DATA_DIR`, `S2_PIXELMATCH_DIR`, `S2_OUT_DIR` 로 바꾼다.

## 구조
`s2fields/common.py` 는 stac·gee 가 공유한다(geojson 읽기, CSV 쓰기, 공통 CLI 인자). `s2fields/classification/plotting.py` 는 그림 스크립트 공통 도우미(작물 색, 구간 경계, 저장).

## scripts/
발표 자료용 일회성 스크립트 (`python experiments/sentinel2/scripts/plots/plot_*.py`, `experiments/sentinel2/scripts/{region_cv,binary_classify,compare_models}.py`).
라이브러리가 아니라 `s2fields.classification` 을 가져다 쓰는 소비자다.
