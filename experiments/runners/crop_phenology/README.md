# cropphen

위성 식생지수 일 단위 시계열에서 작물 생육 단계 **SOS(시작) / Peak(정점) / EOS(종료)** 를 추출하는 라이브러리.
현재 프리셋은 콩(`soybean`)이고, 입력은 PlanetScope 실측 지수 시계열이다.

## 알고리즘 (`cropphen/phenology.py`)
Savitzky-Golay 평활과 1·2차 미분으로 4단계를 거친다. 단계별로 전담 지수를 쓴다.

| 단계 | 지수 (ps) | 지수 (arps) | 이유 |
|---|---|---|---|
| SOS | MSAVI | MSAVI | 토양 배경 영향을 줄여 초기 green-up 포착 |
| Peak | NDRE | GNDVI | red-edge 는 고밀도 캐노피에서 포화가 덜함 (arps 에는 NDRE 없음) |
| EOS | NDRE | GNDVI | 엽록소 감소에 민감 |

- 임계값(`peak_threshold` 등)은 NDVI 범위 기준이라, 다른 지수는 `scale_to_ndvi()` 로 NDVI 범위에 맞춰 넣는다.
- 지수마다 Peak 날짜가 13~25일 어긋나므로 SOS 는 SOS 지수 자신의 봉우리를 기준으로 찾는다 (`_sos_anchors`).
- 곡선 최댓값이 임계값 미만이면 `NoPeakError`(결과에는 `부적합: …`), 그 밖의 실패는 `실패: …`.

## 사용
```python
from cropphen import load_obs, run_fields
obs = load_obs("ps", fields_from="data/raw/cleaned_soy_geojson")    # {sos, peak, eos} -> DataFrame[field_id, date, value]
df, detail = run_fields(obs, year=2026, crop="soybean")     # 필지별 SOS/Peak/EOS 표
```
```bash
python main.py run --fields-from <geojson 폴더>      # 결과: outputs/crop_phenology/result_<작물>.csv
python main.py plots                                 # 지역별 그래프 (outputs/crop_phenology/regions_cleaned_soy/)
python main.py <명령> -h                              # 옵션
```

## 구성
```
cropphen/phenology.py   알고리즘 (CropConfig, extract_phenology, ROLE_INDICES)
cropphen/loader.py      csv 로딩, 일 단위 보간(to_daily), 지수 범위 보정(scale_to_ndvi)
cropphen/pipeline.py    load_obs, run_fields, add_quality
cropphen/report.py      필지별/지역별 그래프
cropphen/cli.py         명령줄 (run / plots)
```

## 환경
- 필수: numpy, scipy, pandas, matplotlib (루트 `pyproject.toml`).
- `--fields-from` 은 geopandas 가 필요하다. 시계열 CSV 의 기본 위치는 `FUSION_OUTPUT_DIR`(기본 `data/interim/fusion`)이고, `--csv` 로 직접 지정할 수도 있다.
- 시각(`acquired`)은 UTC 이고, 일 단위 분석은 `date`(날짜만)를 쓴다.
