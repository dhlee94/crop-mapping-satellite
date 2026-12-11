# 출력 스키마 (`cropllm/schemas.py`)

LLM 응답은 Pydantic 모델 `PhenologyAnalysis` 로 강제한다 (Anthropic: `messages.parse`, Gemini: `response_schema`).

```
PhenologyAnalysis
├─ phenology
│   ├─ sos        str | null   생육 시작일 YYYY-MM-DD
│   ├─ mos        str | null   최성기(피크)일
│   ├─ eos        str | null   생육 종료일
│   └─ reasoning  str          시계열 패턴 근거
├─ crop_classification
│   ├─ candidates[]            확률 높은 순
│   │   ├─ crop_name   str
│   │   └─ probability float   % (합계 100)
│   └─ classification_reasoning str
└─ additional_seasons[]        주 시즌 외의 뚜렷한 시즌 (이모작 등), 하나뿐이면 빈 배열
    ├─ crop_name   str
    ├─ sos / mos / eos   str | null
    └─ note        str
```
`phenology`·`crop_classification` 은 가장 뚜렷한 주 시즌 기준이다.

## 응답 후 검증 (스키마 밖에서 처리)
구조화 출력은 숫자 범위 제약을 못 거는 경우가 있어 응답을 받은 뒤 Pydantic validator 가 보정한다.
- 날짜 형식이 `YYYY-MM-DD` 가 아니면 오류.
- 값이 있는 날짜끼리 `sos ≤ mos ≤ eos` 가 아니면 오류.
- 확률은 음수를 0 으로 처리하고 합계 100 으로 정규화(소수 첫째 자리), 내림차순 정렬.
- 후보가 비었거나 확률 합이 0 이면 오류.

## 예시
```json
{
  "phenology": {"sos": "2026-06-26", "mos": "2026-08-28", "eos": "2026-10-23", "reasoning": "..."},
  "crop_classification": {
    "candidates": [{"crop_name": "콩", "probability": 65.0}, {"crop_name": "벼", "probability": 35.0}],
    "classification_reasoning": "..."
  }
}
```
기존 `run_fields` 결과와 대응: `sos→SOS`, `mos→Peak`, `eos→EOS`.

## 2단계 파이프라인 스키마
```
SeasonList  (1단계: 시즌 추출, 작물은 묻지 않음)
├─ seasons[]   시간순. 뚜렷한 시즌이 없으면 빈 배열
│   ├─ sos / mos / eos   str | null   (관측 구간 밖으로 이어지는 시즌은 보이는 쪽만, 나머지 null)
│   └─ note              str
└─ reasoning   str

SeasonCrops (2단계: 시즌별 작물)
└─ crops[]     시즌당 하나
    ├─ season_no   int                 입력 시즌 번호(1부터)
    ├─ crop        "콩"|"벼"|"마늘"|"양파"|"배추"|"기타"   고정 목록 (자유 서술 금지)
    ├─ probability float               % (확신도 자기평가, 보정되어 있지 않음)
    └─ reason      str
```
날짜 순서 검증(`sos ≤ mos ≤ eos`)은 시즌마다 적용된다. 확신도 보정 문제와 "불확실" 선택지 추가 계획은 [EVAL.md](EVAL.md) 참고.
