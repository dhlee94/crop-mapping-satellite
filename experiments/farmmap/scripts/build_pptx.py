"""지금까지의 FarmMap 논/밭 2025 vs 2026 분석을 구글 슬라이드에서 수정하기 편한 .pptx 로 만든다.
- 16:9 (13.333 x 7.5 in), 흰 배경, 표/차트는 네이티브(구글 슬라이드에서 편집 가능), 그림은 PNG.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import os
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

FM = PATHS.FARMMAP_OUT
OUT = FM / "FarmMap_논밭_2025vs2026_정리.pptx"
FONT = "Noto Sans KR"
INK, SEC, ACC, ACC2, LIGHT, RED = (RGBColor(0x1F, 0x2A, 0x37), RGBColor(0x55, 0x5B, 0x66), RGBColor(0x1B, 0x6E, 0x5A),
                                   RGBColor(0xC0, 0x39, 0x2B), RGBColor(0xEE, 0xF2, 0xF1), RGBColor(0xC0, 0x39, 0x2B))
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def tb(slide, x, y, w, h, text, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
    r.font.color.rgb = color
    return s


def bullets(slide, x, y, w, h, items, size=15, gap=6):
    """items: str 또는 (str, level) 또는 ('**굵게** 나머지' 형식 불가 -> (bold, rest))."""
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = s.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0
        bold_part = None
        if isinstance(it, tuple):
            if isinstance(it[1], int):
                text, lvl = it
            else:
                bold_part, text = it
        else:
            text = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        prefix = "• " if lvl == 0 else "– "
        r0 = p.add_run()
        r0.text = ("    " * lvl) + prefix
        r0.font.size, r0.font.name, r0.font.color.rgb = Pt(size - lvl), FONT, SEC
        if bold_part:
            rb = p.add_run()
            rb.text = bold_part
            rb.font.bold, rb.font.size, rb.font.name, rb.font.color.rgb = True, Pt(size), FONT, INK
        r = p.add_run()
        r.text = text
        r.font.size, r.font.name, r.font.color.rgb = Pt(size - lvl), FONT, INK
    return s


def title(slide, text, sub=None):
    tb(slide, 0.6, 0.35, 12.1, 0.8, text, size=30, bold=True)
    if sub:
        tb(slide, 0.6, 1.05, 12.1, 0.5, sub, size=15, color=SEC)


def image(slide, path, x, y, w, h):
    """박스(w x h) 안에 비율 유지로 맞춰 넣는다 (가운데 정렬)."""
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def table(slide, x, y, w, rows, col_w=None, size=12, row_h=0.4, hl_rows=()):
    nr, nc = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = gs.table
    if col_w:
        for i, cw in enumerate(col_w):
            t.columns[i].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            p = c.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size, r.font.name = Pt(size), FONT
            r.font.bold = i == 0
            r.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else INK
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = ACC if i == 0 else (RGBColor(0xFD, 0xEC, 0xEA) if i in hl_rows else (LIGHT if i % 2 == 0 else RGBColor(255, 255, 255)))
    return t


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def new(t, sub=None):
    s = prs.slides.add_slide(BLANK)
    title(s, t, sub)
    return s


# 1 표지 -----------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = ACC; bg.line.fill.background()
tb(s, 0.8, 2.2, 11.5, 1.6, "FarmMap 논/밭 분류\n2025 vs 2026 리버스 5-fold 비교", size=40, bold=True, color=RGBColor(255, 255, 255))
tb(s, 0.8, 4.3, 11.5, 0.6, "안성 서운 · 해남 산이 / Sentinel-2 5~10월 / 지금까지의 실험 결과 전체 정리", size=18, color=RGBColor(0xDD, 0xEE, 0xE9))
tb(s, 0.8, 6.3, 11.5, 0.5, "2026-11-24", size=14, color=RGBColor(0xDD, 0xEE, 0xE9))

# 2 요약 -----------------------------------------------------------------------------------------
s = new("요약: 2026이 더 확실해졌다는 가설은 지지되지 않았다", "공통 필지, 연도별 영상과 라벨, 지역별 분리, 리버스 k-fold, 시드 3회")
cards = [("안성", "−0.6%p", "2026 정확도가 모든 설정에서 하락\n(관측수 맞춤·3-fold·LogReg·언더샘플링 모두, 필지 단위 부트스트랩 CI 유의)", ACC2),
         ("해남", "+0.6%p", "소폭 상승이지만 CI가 0 근처\nLogReg에서는 +0.05%p로 사라짐 (모델 의존)", ACC),
         ("원인", "영상 vs 라벨", "안성: 영상 효과(라벨은 거의 안 바뀜)\n해남: 라벨 정정이 방향별로 상쇄", SEC)]
for i, (a, b, c, col) in enumerate(cards):
    x = 0.6 + i * 4.1
    box = s.shapes.add_shape(1, Inches(x), Inches(1.9), Inches(3.9), Inches(3.3))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.fill.background()
    tb(s, x + 0.2, 2.0, 3.5, 0.5, a, size=16, bold=True, color=SEC)
    tb(s, x + 0.2, 2.5, 3.5, 1.0, b, size=38 if i < 2 else 30, bold=True, color=col)
    tb(s, x + 0.2, 3.7, 3.5, 1.5, c, size=13, color=INK)
bullets(s, 0.6, 5.5, 12.1, 1.8, [
    ("해남 라벨 정정: ", "논→밭 183개는 64%가 시계열과 일치하지만 밭→논 195개는 68%가 옛 라벨(밭)과 일치"),
    ("일관되게 틀리는 필지: ", "대부분 휴경지가 아니라 반대 클래스처럼 보이는 필지(안성 328개, 해남 208개)"),
], size=14)

# 3 목표와 데이터 ---------------------------------------------------------------------------------
s = new("목표와 데이터", "2025 DB와 2026 DB(팜맵)를 같은 필지끼리 비교")
bullets(s, 0.6, 1.6, 12.1, 2.2, [
    ("목표: ", "2025 → 2026 으로 갈수록 논/밭 5-fold 정확도가 올라 데이터가 더 확실해졌음을 보이기"),
    ("비교: ", "2025 영상 + 2025 라벨  vs  2026 영상 + 2026 라벨 (두 해 모두 있는 UID만, 2026 중복 UID 제외, 논/밭만)"),
    ("결과 필지: ", "안성 서운 5,466개 / 해남 산이 6,867개"),
    ("영상: ", "Sentinel-2 SR(Google Earth Engine), 5~10월, SCL 구름 마스킹, 필지 내 유효면적 ≥ 50% 관측만 사용"),
], size=15)
image(s, FM / "figures" / "fig1_field_funnel_v2.png", 0.6, 3.9, 12.1, 3.4)

# 4 클래스 비율과 라벨 변경 -----------------------------------------------------------------------
s = new("클래스 비율과 라벨이 바뀐 필지", "논/밭 두 해 모두 있는 필지 기준")
image(s, FM / "figures" / "fig2_class_ratio.png", 0.6, 1.5, 7.6, 2.55)
image(s, FM / "figures" / "fig3_class_change.png", 0.6, 4.15, 7.6, 2.5)
bullets(s, 8.5, 1.6, 4.3, 5.5, [
    ("필지 수 기준 논:밭 ", "안성 34.7 : 65.3, 해남 46.5 : 53.5"),
    ("면적 기준 논:밭 ", "안성 51.4 : 48.6, 해남 52.8 : 47.2"),
    ("논↔밭 라벨 변경 ", "안성 11개(0.2%), 해남 378개(5.5%)"),
    ("해남 변경 필지는 ", "모두 2025-12 영상으로 재판독된 것"),
    "안성은 클래스 불균형이 있어 논:밭 1:1 언더샘플링도 따로 실험",
], size=14)

# 5 실험 설계 -------------------------------------------------------------------------------------
s = new("실험 설계", "지역별(안성/해남), 연도별로 따로 학습·평가")
bullets(s, 0.6, 1.6, 6.0, 5.5, [
    ("리버스 k-fold: ", "1개 fold로 학습, 나머지 k−1개로 검증. 필지는 k−1번 검증되고 필지별로 맞은/틀린 횟수 기록"),
    ("fold 배정: ", "필지(UID) 단위, (2025라벨+2026라벨) 조합으로 층화, 두 해에 동일하게 적용"),
    ("시드 3회, ", "정확도 차이의 신뢰구간은 필지 단위 부트스트랩"),
    ("필지 결과 CSV ", "필지별 n_correct / n_wrong / 예측 / 면적 저장"),
], size=14)
bullets(s, 6.9, 1.6, 5.9, 5.5, [
    ("모델: ", "RandomForest(300 트리, class_weight 균형) 기본, LogReg(표준화) 비교"),
    ("관측수 맞춤: ", "필지·월별로 두 해의 유효 관측 수를 최소값에 맞춰 부분표집"),
    ("특징 v1(69개): ", "월별 중앙값 10밴드+NDVI(5~10월) + NDVI 최댓값/평균/표준편차"),
    ("특징 v2(111개): ", "v1 + 월별 NDWI·MNDWI·NDMI + 시즌 극값(최대/최소/평균/표준편차/범위) + 최대 발생 DOY"),
    ("영상×라벨 2×2: ", "영상 연도를 고정하고 라벨만 2025/2026으로 바꿔 영상 효과와 라벨 효과를 분리"),
], size=14)

# 6 정확도 결과 -----------------------------------------------------------------------------------
s = new("정확도 변화 (2026 − 2025, %p)", "안성은 모든 설정에서 하락, 해남은 소폭 상승하나 모델에 따라 사라짐")
cd = CategoryChartData()
cd.categories = ["RF 5-fold", "RF 관측수 맞춤", "RF v2 특징", "RF 3-fold", "LogReg 3-fold"]
cd.add_series("안성", (-0.37, -0.64, -0.64, -0.56, -0.78))
cd.add_series("해남", (0.46, 0.65, 0.65, 0.61, 0.05))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(7.4), Inches(5.3), cd)
ch = gf.chart
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12); ch.legend.font.name = FONT
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.font.size = Pt(11); pl.data_labels.font.name = FONT; pl.data_labels.number_format = '+0.00;-0.00'
pl.data_labels.number_format_is_linked = False
pl.series[0].format.fill.solid(); pl.series[0].format.fill.fore_color.rgb = ACC2
pl.series[1].format.fill.solid(); pl.series[1].format.fill.fore_color.rgb = ACC
ch.category_axis.tick_labels.font.size = Pt(11); ch.category_axis.tick_labels.font.name = FONT
ch.value_axis.tick_labels.font.size = Pt(11); ch.value_axis.tick_labels.font.name = FONT
ch.value_axis.has_major_gridlines = False
table(s, 8.3, 1.7, 4.6, [["", "안성", "해남"],
                        ["RF 5-fold 2025", "92.07", "92.07"], ["RF 5-fold 2026", "91.70", "92.53"],
                        ["v2 특징 2025", "92.19", "91.97"], ["v2 특징 2026", "91.54", "92.62"]],
      col_w=[2.2, 1.2, 1.2], size=12, row_h=0.38)
bullets(s, 8.3, 3.8, 4.6, 3.4, [
    "안성의 하락은 관측수 맞춤·3-fold·LogReg·언더샘플링 모두에서 유의",
    "해남 상승은 CI [+0.02, +1.28](맞춤), 3-fold는 [−0.02, +1.25]로 0 근처",
    "LogReg에서 해남은 +0.05%p, 개선이 모델 의존적",
], size=13)
notes(s, "정확도 절댓값은 5-fold(RF) 기준. 그래프는 2026 − 2025. A=RF 5-fold v1, C=관측수 맞춤, F=v2 특징, J=3-fold, M=LogReg 3-fold.")

# 7 원인 분리 -------------------------------------------------------------------------------------
s = new("영상 효과 vs 라벨 효과 분리", "영상 연도를 고정하고 라벨만 교체한 2×2 실험과 추가 실험")
table(s, 0.6, 1.7, 12.1, [
    ["실험", "안성", "해남"],
    ["2×2 (5-fold): 라벨 효과", "≈ 0", "+0.38%p (n.s.), 라벨이 바뀐 378개는 +4.1%p"],
    ["5~6월 데이터만 (영상 효과)", "−0.95%p", "+3.13%p (라벨 효과 +0.07)"],
    ["논:밭 1:1 언더샘플링 (3-fold)", "−0.68%p 유의 (논 −1.01, 라벨 효과 0)", "-"],
    ["LogReg (3-fold)", "−0.78%p 유의", "+0.05%p, 바뀐 378개 라벨 효과 −1.4 (RF는 +4.6)"],
], col_w=[3.9, 3.6, 4.6], size=13, row_h=0.55)
bullets(s, 0.6, 4.7, 12.1, 2.5, [
    ("안성: ", "라벨은 거의 안 바뀌었고(11개) 하락은 영상 효과"),
    ("해남: ", "라벨 효과는 작고 모델 의존적, 라벨이 바뀐 필지에서만 RF로 +4.1%p"),
    ("7~8월 호우 가설: ", "5~6월만 써도 안성이 하락(−0.95%p) → 호우 때문이라는 설명은 기각"),
], size=15)

# 8 안성 영상 커버리지 ----------------------------------------------------------------------------
s = new("안성 영상 커버리지 (유효 관측)", "5~10월, 구름 제외 후 필지별 유효 관측 수")
image(s, FM / "results_matched" / "coverage_anseong.png", 0.6, 1.6, 12.1, 3.6)
bullets(s, 0.6, 5.4, 12.1, 1.9, [
    "필지당 유효 관측 중앙값: 2025 13회, 2026 19회 (2026이 더 많음)",
    "단, 2026년 7월은 필지당 1.5회로 희박, 관측 0회인 필지 8.2% (2025는 0%)",
    "관측수 맞춤으로 보정해도 하락이 유지됨 → 관측 수만의 문제는 아님",
], size=15)

# 9 클래스 분리도 ---------------------------------------------------------------------------------
s = new("논/밭 클래스 분리도", "PCA, 시계열 변동성, 물 지수")
image(s, FM / "results_matched" / "pca_2025_vs_2026.png", 0.6, 1.5, 5.8, 5.6)
bullets(s, 6.7, 1.6, 6.1, 5.6, [
    ("논은 균질, 밭은 이질: ", "피크 NDVI 변동계수 논 0.08~0.10, 밭 0.16~0.20"),
    ("3σ 이탈 논(6~7%)의 ", "정확도는 15~28%"),
    ("강한 분리 변수: ", "SWIR B11, 6월 MNDWI, NDMI"),
    ("PCA 분리도, Cohen's d: ", "안성은 하락, 해남은 혼재"),
    ("클래스 중심 거리 ÷ 퍼짐: ", "값이 높을수록 좋음(낮은 것이 좋은 신호가 아님)"),
], size=14)
notes(s, "참고 그림: class_ndvi_curves.png, water_index_curves.png (results_matched 폴더).")

# 10 틀린 필지 수 --------------------------------------------------------------------------------
s = new("N번 이상 틀린 필지 (4번 검증 중)", "v2 특징, 5-fold, 관측수 맞춤. 시드 3개 중 2개 이상에서 기준 충족 시 해당 필지")
table(s, 0.6, 1.7, 12.1, [
    ["지역", "기준", "2025", "2026", "지속", "해소(2025만)", "신규(2026만)"],
    ["안성", "2번 이상", 444, 470, 362, 82, 108],
    ["안성", "3번 이상", 400, 426, 328, 72, 98],
    ["안성", "4번 모두", 343, 368, 274, 69, 94],
    ["해남", "2번 이상", 569, 524, 250, 319, 274],
    ["해남", "3번 이상", 497, 473, 208, 289, 265],
    ["해남", "4번 모두", 430, 409, 174, 256, 235],
], col_w=[1.4, 1.9, 1.5, 1.5, 1.5, 2.2, 2.1], size=13, row_h=0.45, hl_rows=(2, 5))
bullets(s, 0.6, 5.1, 12.1, 2.2, [
    ("지속: ", "두 해 모두 틀림, 해소: 2025만 틀림(좋아짐), 신규: 2026에서 새로 틀림(나빠짐)"),
    ("안성은 지속이 약 77%, ", "라벨 변경은 10개뿐, 면적 중앙값 1,960m² (나머지 1,182m²)"),
    ("해남은 해소·신규가 크게 교체, ", "이 필지의 47%(357개)가 라벨이 바뀐 필지. 해소 182, 신규 169로 순효과 +13개"),
], size=14)

# 11 해남 라벨 정정 검증 ------------------------------------------------------------------------
s = new("해남 라벨 정정 방향별 검증", "라벨이 바뀌지 않은 6,489개로 학습한 RF·LogReg가 바뀐 378개를 판정(영상 2025·2026 × 모델 2개, 4개 모두 일치 시)")
table(s, 0.6, 1.9, 5.6, [
    ["바뀐 방향", "필지", "새 라벨 일치", "옛 라벨 일치", "엇갈림"],
    ["논 → 밭", 183, "117 (64%)", "33 (18%)", "33 (18%)"],
    ["밭 → 논", 195, "53 (27%)", "133 (68%)", "9 (5%)"],
], col_w=[1.2, 0.8, 1.4, 1.4, 0.8], size=12, row_h=0.5, hl_rows=(2,))
bullets(s, 0.6, 3.7, 5.6, 3.6, [
    ("밭→논 정정은 ", "시계열과 안 맞는 경우가 많음 (7~9월 NDVI 0.2 안팎, 밭 모양)"),
    ("논→밭 정정은 ", "대체로 맞음"),
    "판정자 자체 정확도 95.2~95.5%, 단 경계 필지에서는 덜 정확할 수 있음",
    "밭→논 변경이 지목·휴경·이모작 등 다른 기준일 가능성은 확인 못함",
], size=13)
image(s, FM / "results_matched_v2" / "haenam_changed_curves.png", 6.4, 1.9, 6.5, 4.9)

# 12 지속 필지의 정체 ----------------------------------------------------------------------------
s = new("일관되게 틀리는 필지는 어떤 필지인가", "지속(2025·2026 모두 3번 이상 틀림) vs 같은 라벨의 정상 필지, 영상 2026")
table(s, 0.6, 1.7, 7.4, [
    ["지역·라벨", "n", "7~9월 NDVI", "5~7월 MNDWI", "지목 '답'"],
    ["안성 논", 183, "0.63 / 0.71", "−0.33 / −0.01", "79% / 95%"],
    ["안성 밭", 145, "0.71 / 0.59", "−0.11 / −0.33", "79% / 25%"],
    ["해남 논", 159, "0.41 / 0.75", "−0.34 / 0.08", "59% / 88%"],
    ["해남 밭", 49, "0.69 / 0.32", "−0.12 / −0.34", "47% / 6%"],
], col_w=[1.5, 0.7, 1.8, 1.9, 1.5], size=12, row_h=0.45)
tb(s, 0.6, 3.95, 7.4, 0.35, "각 칸은 (지속 / 정상) 값", size=11, color=SEC)
bullets(s, 0.6, 4.35, 7.4, 3.0, [
    ("지속 밭의 약 90%(174/194)는 ", "여름 NDVI 0.6 이상으로 논처럼 보임, 지목도 '답' 비율 높음"),
    ("해남 지속 논 159개 중 90개는 ", "여름 NDVI 0.45 미만, 10월 상승: 휴경·동계작물 후보. 시즌 내내 NDVI 0.5 미만은 3%뿐"),
    ("DB 제외사유 표시는 ", "모든 그룹에서 1% 미만 → DB로 휴경 확인 불가"),
], size=13)
image(s, FM / "results_matched_v2" / "wrong_profile_ndvi.png", 8.3, 1.5, 4.6, 5.8)
notes(s, "휴경·이모작·라벨 오류의 구분은 위성 시계열만으로는 어렵다. 현장 확인이나 다른 연도 영상 이력이 필요.")

# 13 결론 -----------------------------------------------------------------------------------------
s = new("결론, 한계, 다음 단계")
bullets(s, 0.6, 1.4, 6.0, 5.8, [
    ("결론", 0),
    ("원래 가설(2026이 더 확실)은 지지되지 않음", 1),
    ("안성: 모든 설정에서 일관되게 하락, 영상 효과", 1),
    ("해남: 약한 개선이 모델 의존적, 라벨 정정은 방향별로 상쇄", 1),
    ("한계", 0),
    ("3번 이상 틀린 필지 수 등은 사후 지표(post-hoc)", 1),
    ("시드 3회, 10회 재실행은 중단", 1),
    ("데이터는 5~10월 (4월은 추출 안 함)", 1),
], size=15)
bullets(s, 6.9, 1.4, 5.9, 5.8, [
    ("다음 단계 후보", 0),
    ("팜맵 담당자에게 지속 필지·밭→논 정정 기준 확인", 1),
    ("7~8월만 쓴 2025 vs 2026 비교 / 4월 추가 추출", 1),
    ("LightGBM·SVM 등 모델 추가, 시드 10회", 1),
    ("안성 2026 오류 분석 (영상 효과의 정체)", 1),
    ("틀린 필지 수 지표를 LogReg에도 적용", 1),
], size=15)

# 14 부록 -----------------------------------------------------------------------------------------
s = new("부록: 결과 폴더와 파일", f"{FM}{os.sep} 하위")
table(s, 0.6, 1.6, 12.1, [
    ["폴더", "내용"],
    ["results/", "RF 5-fold v1 (관측수 맞춤 전)"],
    ["results_matched/", "관측수 맞춤 v1 + PCA, 클래스 통계, 물 지수, 커버리지 분석"],
    ["results_matched_v2/", "v2 특징 + 특징 중요도, wrong_ge2/3/4.csv, haenam_changed_judge.csv, wrong_profile_*"],
    ["results_label_swap/ (_k3, _k3_logreg)", "영상×라벨 2×2 (5-fold, 3-fold, LogReg)"],
    ["results_may_jun/", "5~6월만 사용한 결과"],
    ["results_undersample_anseong_k3/", "안성 논:밭 1:1 언더샘플링"],
    ["work/", "AOI, 필지 메타, Sentinel-2 통계 CSV"],
], col_w=[4.6, 7.5], size=12, row_h=0.46)
tb(s, 0.6, 5.6, 12.1, 0.6, f"Earth Engine 프로젝트 ID: {os.environ.get('EE_PROJECT', '(EE_PROJECT 미설정)')}    /    venv: .venv", size=13, color=SEC)

prs.save(OUT)
print("saved", OUT, len(prs.slides._sldIdLst), "slides")
