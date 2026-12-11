# 실험 정리 (전체 지도)

2026-11 ~ 12월에 한 실험을 질문 기준으로 묶어 정리한 문서입니다. 각 실험의 상세는 주제별 문서와 원본 리포트에 있고, 여기서는 **무엇을 물었고, 무엇을 했고, 무엇이 나왔는지**를 한 장에 모았습니다.

> 이 문서의 수치는 기존 리포트(`outputs/…/report*.md`, `experiments/llm_phenology/docs/*.md`)에서 옮겼고 새로 계산하지 않았습니다. FarmMap 실험은 별도 리포트가 없어서 발표 자료 생성 스크립트(`experiments/farmmap/scripts/build_pptx.py`)의 문구에서 옮겼습니다. 각 문서 끝에 출처를 적었습니다.

## 1. 한눈에 보기

| # | 질문 | 데이터 | 결론 (한 줄) | 문서 |
|---|---|---|---|---|
| A1 | 3/10/20/30m 격자에서 필지는 얼마나 혼합 셀에 놓이나 | SkySat 0.5m, 안성 60필지 | 10m에서 면적의 약 59%, 3m에서 약 19%가 혼합 셀. 20·30m는 순수 셀이 거의 없음 | [01](experiments/01_extraction_methods.md) |
| A2 | 주변 경작지가 불일치 필지의 원인인가 | SkySat + FarmMap, 23필지 | 밭인데 논 특성 필지는 주변 논 비율이 높았으나 표본이 작고 면적 기준 | [01](experiments/01_extraction_methods.md) |
| A3 | 실제 S2/PS 영상에서 대표값 기법(mean/median/weighted)에 우열이 있나 | SkySat GT, S2 10필지·PS 59필지 | 센서 기울기를 보정하면 차이가 사라짐. 우열 확정 불가 | [01](experiments/01_extraction_methods.md) |
| A4 | 시계열에서 기법 7종은 다른가 | PS·S2 204필지, 7,383필지 XGBoost | 시계열 매끄러움은 같음. 6종 분류에서는 weighted 계열이 mean보다 +0.04~0.05 macro-F1 | [01](experiments/01_extraction_methods.md) |
| A5 | median이 뽑는 셀 위치는 안정적인가 | 4~5필지 case study | 위치는 계속 바뀌지만 값은 대체로 비슷 | [01](experiments/01_extraction_methods.md) |
| B1 | S2 통계만으로 5작물 분류가 되나 | 5,549필지, XGBoost | 무작위 5-fold 정확도 94.9%. median≈mean, 분포 통계(std/p25/p75) 추가 시 +0.013 | [02](experiments/02_crop_classification_s2.md) |
| B2 | 필지-픽셀 매칭 전략 10종 중 무엇이 좋은가 | 5,546필지, XGBoost | PCS 1×1만 일관되게 나쁨. 나머지 집계 방식 차이는 시드 노이즈 수준 | [02](experiments/02_crop_classification_s2.md) |
| B3 | 공통 GDD 시간축이 지역 일반화에 도움이 되나 | 31개 시군, XGBoost + KMA GDD | 아님. 지역 분할에서는 달력 축이 일관되게 우수. 원인은 "비어 있는 구간 패턴이 지역 지문이 됨" | [02](experiments/02_crop_classification_s2.md) |
| B4 | 어떤 피처가 중요한가 | iqm_full 260피처 | 가을·여름 구간 제거 시 가장 크게 하락(-0.006~-0.007). 지수 하나를 빼도 거의 변화 없음 | [02](experiments/02_crop_classification_s2.md) |
| C1 | 2026 팜맵이 2025보다 더 "확실한" 라벨인가 | 안성 5,466 / 해남 6,867 필지 | 가설 지지 안 됨. 안성은 모든 설정에서 하락, 해남은 모델 의존 | [03](experiments/03_farmmap_paddy_upland.md) |
| C2 | 논/밭을 XGBoost와 LLM 중 어느 쪽이 더 잘 가르나 | 평가 100필지 | XGBoost 92% vs LLM(Haiku) 78% (5~10월). 단순 프롬프트 기준 | [03](experiments/03_farmmap_paddy_upland.md) |
| D1 | LLM이 시계열로 생육 단계·작물을 판정할 수 있나 | 해남 20필지 외, Sonnet/Haiku | 최종 구성(여름 곡선 지표 포함)에서 해남 20필지 86.5%(10회 합산). 오답은 소수 필지에 집중 | [04](experiments/04_llm_phenology.md) |

## 2. 시간 순서

| 시기 | 작업 |
|---|---|
| 11-13 ~ 11-18 | PlanetScope 시계열 수집, 생육 단계 추출(`cropphen`) |
| 11-20 | S2 필지 통계(GEE) + RF 작물 분류, 발표 슬라이드 1~9 |
| 11-23 ~ 11-26 | FarmMap 논/밭 2025 vs 2026 비교 (C1) |
| 11-30 ~ 12-01 | LLM 생육 단계·작물 분류 14차까지 (D1), 논/밭 XGBoost vs LLM (C2) |
| 12-02 ~ 12-03 | SkySat 격자 분석, 실제 위성 검증, 시계열 검증, 5작물 (A1~A5, B1) |
| 12-07 ~ 12-10 | 픽셀 매칭 전략 10종, 분포 통계, 피처 분석, GDD 시간축 (B2~B4, B3) |
| 12-10 ~ 12-11 | 폴더 구조 재편 |

## 3. 큰 그림에서 보이는 것

1. **필지 대표값을 어떻게 뽑느냐는 생각보다 중요하지 않았다.** mean / median / weighted / IQM 사이의 차이는 대부분 시드 변동이나 신뢰구간 안이었다(A3, A4, B1, B2). 예외는 PCS 1×1(대표점 하나)이 일관되게 나빴던 것, 그리고 클래스가 많고 필지가 작을 때(A4, 6종 분류) weighted 계열이 유리했던 것이다.
2. **평가 방식이 점수를 좌우한다.** 무작위 5-fold는 0.97, 지역 단위 검증은 0.30 안팎(B2, B3). 작물이 지역에 거의 고정돼 있어서(양파=고흥, 마늘=의성 등) 무작위 분할은 지역을 맞히는 것일 수 있다.
3. **작은 표본에서 나온 결론은 방향만 본다.** SkySat 기반 실험(A1~A3)은 안성 한 곳, 10~60필지다. LLM 실험(D1)은 해남 20필지다.
4. **라벨의 질이 문제인 구간이 있다.** FarmMap에서 일관되게 틀리는 필지는 휴경지가 아니라 반대 클래스처럼 보이는 필지였다(C1). LLM의 반복 오답 필지도 라벨 오류 가능성이 있다(D1, 확인 못함).

## 4. 결과 문서가 따로 없는 작업 (기반 작업)

| 작업 | 위치 | 비고 |
|---|---|---|
| 생육 단계(SOS/Peak/EOS) 추출 | `src/cropphen/` | Savitzky-Golay 평활 + 미분. 콩 프리셋. 정량 평가 문서는 없음 |
| 기상 수집·GDD | `experiments/kma_weather/`, `src/kma_weather/` | 결과는 B3에서 사용 |
| Sentinel-2 필지 통계(GEE/STAC) | `src/s2fields/` | B1~B4의 입력 |
| 논 분석 | `experiments/rice_analysis/` | step1(인벤토리)만 존재. 후속 단계 없음 |

## 5. 재현할 때 알아둘 것

- 원본 영상·필지 데이터와 수집(다운로드) 스크립트는 이 저장소에 포함하지 않았다. 결과 표와 그림은 `outputs/` 아래 리포트에 있다.
- 경로 규칙은 `configs/paths.py` 한 곳에 모여 있다(환경변수로 재지정 가능).
- 이 문서의 "원본 리포트" 링크는 모두 현재 폴더 구조 기준이다.
