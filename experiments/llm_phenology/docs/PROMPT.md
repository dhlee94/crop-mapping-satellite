# 입력 변환과 프롬프트 (`cropllm/formatter.py`, `cropllm/prompts.py`, `cropllm/analyzer.py`)

## 입력 형식 (기존 코드와 동일)
`cropphen.load_obs()` 반환값: `{"sos": df, "peak": df, "eos": df}`, 각 df 는 `[field_id, date, value]`.
- `field_id` 예: `충남_천안시:F007`, `date` 는 `Timestamp`.
- 값은 NDVI 범위(약 0.15~0.88)로 보정된 지수. sos=MSAVI, peak/eos=NDRE(또는 GNDVI).
- 결측은 NaN 이 아니라 **그 날짜 행이 없음**. 기존 알고리즘의 일 단위 보간(`to_daily`)은 LLM 입력에 쓰지 않는다.

## 포맷터
`format_field_series(obs, field_id, year)` → `(CSV 텍스트, info)`
- 세 지수를 날짜 기준으로 합치고, 같은 날 여러 관측은 평균.
- 한 지수만 없는 날은 **빈 칸**으로 둔다(보간하지 않음).
- `year` 를 주면 그 해 1/1~12/31 만 사용.
- info: 관측 일수, 첫·마지막 날짜, 최대 관측 공백(일). 프롬프트 머리말에 요약으로 들어간다.

## 프롬프트 구성
- **시스템 프롬프트**: 역할, 입력 설명(세 지수의 용도), 데이터 품질(결측·구름 노이즈 가능, 단발성 이상치 무시), SOS/MOS/EOS 정의, 작물 분류 단서(콩·벼·마늘·양파·배추의 시기 특성).
- **사용자 메시지**: 필지 ID, 연도, 관측 요약, ` ```csv ``` ` 블록.
- 근거가 부족하면 날짜를 억지로 채우지 않고 `null`.

## provider 별 호출
| provider | SDK | 구조화 방식 | 비고 |
|---|---|---|---|
| anthropic | `anthropic` | `messages.parse(output_format=...)` | 거부(refusal) 응답은 예외 |
| gemini | `google-genai` | `response_schema` + JSON 응답 후 `model_validate_json` | `system_instruction` 때문에 `v1beta` API 사용 |

`max_tokens` 기본 8192 (Gemini 는 사고 토큰이 포함되므로 낮추면 응답이 비는 경우가 있음).
모델 우선순위: 생성자 인자 > `.env` 의 `CROPPHEN_LLM_MODEL` > provider 기본값.

## 센서·단계별 프롬프트 (`cropllm/prompts.py`)
- 통합형: `SYSTEM_PROMPT`(PlanetScope), `SYSTEM_PROMPT_S2`(Sentinel-2 지수/밴드), `SYSTEM_PROMPT_FUSION`(ps_*/s2_* 열). 분석기 생성 시 `sensor="ps"|"s2"|"fusion"` 로 고른다.
  Sentinel-2·융합용은 한 필지에 시즌이 여럿일 수 있다는 설명과 `additional_seasons` 작성 지시가 들어 있다.
- 2단계 파이프라인: `stage1_system(sensor)`(시즌 추출, 작물은 묻지 않음), `STAGE2_SYSTEM`(시즌별 작물, 고정 목록).
  2단계 입력은 `stage2_prompt(..., variant)` 로 만든다: A 날짜+지역 / B +전체 시계열 / C +시즌별 요약값 / D +여름 곡선 지표(`cropllm/features.py`).
  1단계가 sos/eos 를 null 로 낸 경우 관측 구간의 처음/끝으로 채우고 "대체값" 표시를 붙인다 (`resolve_seasons`).
- 지역·기후 힌트(`formatter.region_text`)는 `use_region=False` 로 끌 수 있다. 정답 라벨(작물, year_season)은 입력에 넣지 않는다.

## 수정 포인트
- 프롬프트 문구: `cropllm/prompts.py`.
- 입력 컬럼/기간, 지역·기후 힌트: `cropllm/formatter.py`.
- 새 provider 추가: `analyzer.py` 의 `DEFAULT_MODELS`, `KEY_ENV`, `_make_client`, `analyze`/`call` 분기, `_call_<provider>` 추가.
