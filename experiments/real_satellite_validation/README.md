# real_satellite_validation — 1차 정리

> **위치 안내(2026-12 구조 변경)**: 이 문서의 `output/`, `figures/`, `report_real_validation.md` 는 `outputs/experiments/real_satellite_validation/` 에 있다(코드 `src/` 와 매칭 목록 `data/` 는 이 폴더).

실제 Sentinel-2(10m)·PlanetScope(3m) 영상에서 필지 대표값 추출 기법 4종(mean / median / weighted / weighted_50)을 SkySat 0.5m GT와 비교한 실험. 상세는 `report_real_validation.md`.

## 1차 결론
1. **S2/PS 모두 기법 간 우열을 확정하지 못했다.** 센서 간 기울기(gain)를 보정하면 mean·weighted·weighted_50의 오차가 같아진다(S2 NDVI 보정 정규화 RMSE 0.47~0.49, 고편차 15필지 0.51~0.60이며 차이의 95% CI가 0을 포함).
2. **편향만 제거하는 ubRMSE는 기법 비교에 부적절했다.** S2·PS가 SkySat보다 필지 간 값의 폭이 넓어서(기울기 1.1~1.8), 가장자리 혼합으로 값이 눌리는 mean이 우연히 유리해 보였다.
3. **PS 3m는 4가지 기법이 사실상 같다**(보정 0.35, 고편차 0.41). 단, PS는 필지 클립이라 경계 셀이 일부 마스킹되어 혼합 픽셀 영향이 약하게 보였을 가능성이 있다.
4. **median은 표본 의존적이다.** 기존 S2 10필지에서 가장 좋았지만 +4일 11필지에서는 가장 나빴다.

## 표본
| 표본 | 필지 | 조건 |
|---|---|---|
| S2 ±2일 | 10 | 필지 내 구름 0%, 모두 9월 촬영 |
| S2 고편차 확장(+4일) | 11 | 내부 SD ≥ 0.105, 10-08 S2, PS로 수확 필터(NDVI 변화 ≤ 0.03) 통과 |
| PS | 59 (고편차 20) | udm2 clear=1, 클립 |

## 한계
- S2 표본이 작다(10 / 15필지). 구간별 분해는 n=2~5라 참고용이다.
- PS는 Unclipped 원본이 아니다(경계 셀 부분 마스킹, EPSG:4326 재샘플 격자).
- 10-08 S2는 SkySat과 4일 차이로 작물 변화가 오차에 섞여 있다.
- MSAVI 식은 SkySat 지수 식을 확인하지 못해 표준식을 가정했다.
- 진단 그림 배경은 SkySat NDVI(RGB는 정리 때 삭제됨).

## 구성

> 영상 검색·다운로드 단계(`s1`·`s2_download`·`s7`·`s9`) 중 조회·다운로드 스크립트는 이 저장소에 포함하지 않았다.
```
report_real_validation.md   최종 리포트
figures/                    scatter_ndvi_{S2,PS}, scatter_highhet_ndvi_S2, spread_ndvi_*, diag_1~5
output/                     extract_long*.csv, metrics_*.csv, spread_ndvi.csv, field_heterogeneity.csv, harvest_filter.csv
data/                       최종 매칭 목록 csv (s2_match, ps_match, s2_ext_match, ps_ext_match, ext_targets) + PS 후보 목록(ps_candidates, s1 입력)
src/                        s1_match → s2_download → s3_extract → s4_evaluate → s5_diagnostics → s6_calibrated
                            → s7_extend_match → s8_heterogeneity → s9_extend_download → s10_harvest_filter → s11_ext_eval
```
정리 단계에서 다운로드한 S2 윈도·PS 클립(`data/s2, s2_ext, ps, ps_ext`)과 진단 그림 중간 파일(`output/cells`)은 삭제했다. 재현하려면 `s2_download.py`, `s9_extend_download.py`로 다시 받는다(승인 필요한 외부 다운로드, 합쳐서 약 1.5MB).
실행은 `PYTHONIOENCODING=utf-8`, venv `.venv`. `s1`, `s2_download`, `s7`, `s9`는 외부 조회·다운로드를 하므로 재실행 시 주의.

## 다음에 할 만한 것
- 추가 날짜(새 SkySat 촬영 + 구름 없는 S2)로 S2 표본 확대.
- Unclipped PS가 확보되면 PS 혼합 픽셀 효과 재평가.
- 센서 기울기 차이(SkySat vs S2/PS) 원인 분리(밴드 응답, 대기보정).
