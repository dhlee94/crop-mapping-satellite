"""전처리(v2) 흐름 그림: 필지 선정 -> 영상 추출 -> 품질 필터 -> 관측 수 맞춤 -> 특징 생성(111개)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch

rcParams["font.family"] = "Noto Sans KR"; rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, TEAL = "#fcfcfb", "#0b0b0b", "#52514e", "#1b6e5a"
BOX, V1, V2 = "#eef2f1", "#e4edf8", "#fdebe4"
fig, ax = plt.subplots(figsize=(16, 9), facecolor=SURF)
ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off"); ax.set_facecolor(SURF)


def box(x, y, w, h, title, lines, fc, tsize=14, lsize=11.5, edge="#c9d3d0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=edge, lw=1.2))
    ax.text(x + .2, y + h - .22, title, fontsize=tsize, fontweight="bold", color=TEAL, va="top")
    ax.text(x + .2, y + h - .8, "\n".join(lines), fontsize=lsize, color=INK, va="top", linespacing=1.5)


ax.text(.2, 8.7, "전처리 흐름 (특징 v2): 연도별 영상·라벨 → 필지 단위 111개 특징", fontsize=18, fontweight="bold", color=INK, va="center")
top = [
    ("① 필지 선정", ["FarmMap 2025·2026 DB", "두 해 모두 있는 UID만", "2026 중복 UID 제외", "논/밭 클래스만 사용", "", "→ 안성 5,466개", "   해남 6,867개"]),
    ("② 영상 추출 (GEE)", ["Sentinel-2 SR Harmonized", "5~10월, 연도별로 따로", "(2025 영상↔2025 라벨)", "SCL 로 구름 마스킹", "필지 통계만 추출", "10m: B02 B03 B04 B08 NDVI", "20m: B05 B06 B07 B8A B11 B12"]),
    ("③ 품질 필터", ["필지 안 유효(구름 제외)", "면적 비율이 50% 미만인", "관측은 버림", "", "(valid_frac ≥ 0.5 만 사용)"]),
    ("④ 관측 수 맞춤", ["필지×월별로 두 해의", "유효 관측 수를 작은 쪽에", "맞춰 무작위 부분표집", "(시드마다 다르게 추출)", "", "관측 수가 아닌 영상 자체의", "차이를 보려는 단계"]),
]
w, gap, x0, y0, h = 3.6, .4, .2, 5.0, 3.3
for i, (t, ls) in enumerate(top):
    x = x0 + i * (w + gap)
    box(x, y0, w, h, t, ls, BOX)
    if i < 3:
        ax.annotate("", xy=(x + w + gap - .03, y0 + h / 2), xytext=(x + w + .03, y0 + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=SEC, lw=2))

ax.annotate("", xy=(x0 + 3 * (w + gap) + w / 2, 4.62), xytext=(x0 + 3 * (w + gap) + w / 2, y0 - .03),
            arrowprops=dict(arrowstyle="-|>", color=SEC, lw=2))
ax.text(.2, 4.4, "⑤ 특징 생성 (필지당 111개)", fontsize=15, fontweight="bold", color=INK, va="center")

blocks = [
    (3.3, "월별 밴드 중앙값 (66)", ["11개 밴드 × 5~10월", "B02 B03 B04 B08 NDVI", "B05 B06 B07 B8A B11 B12", "빈 월은 필지 내 선형보간,", "그래도 없으면 필지 중앙값"], V1),
    (2.1, "NDVI 요약 (3)", ["월별 NDVI 의", "시즌 최댓값", "평균", "표준편차"], V1),
    (3.1, "월별 물 지수 (18)", ["NDWI  (B03, B08)", "MNDWI (B03, B11)", "NDMI  (B08, B11)", "각 지수 × 6개월", "월별 밴드 중앙값으로 계산"], V2),
    (3.3, "시즌 극값 (20)", ["NDWI · MNDWI · NDMI · NDVI", "× 최대·최소·평균·", "   표준편차·범위", "관측 단위(모든 촬영일)로", "계산"], V2),
    (2.7, "담수·시기 (4)", ["5~7월 MNDWI 최댓값", "5~6월 NDVI 최솟값", "MNDWI 최대 촬영일(DOY)", "NDVI 최대 촬영일(DOY)"], V2),
]
x = .2
for bw, t, ls, fc in blocks:
    box(x, .9, bw, 3.1, t, ls, fc, tsize=13, lsize=11)
    x += bw + .3
ax.add_patch(FancyBboxPatch((.2, .18), .3, .28, boxstyle="round,pad=0,rounding_size=0.04", fc=V1, ec="#c9d3d0"))
ax.text(.6, .32, "기본 특징", fontsize=11, color=SEC, va="center")
ax.add_patch(FancyBboxPatch((2.0, .18), .3, .28, boxstyle="round,pad=0,rounding_size=0.04", fc=V2, ec="#c9d3d0"))
ax.text(2.4, .32, "물 지수·시즌 특징 추가분 (+42)", fontsize=11, color=SEC, va="center")
ax.text(15.8, .32, "→ 리버스 k-fold (RF 300 트리, 시드 3회)", fontsize=12, color=INK, va="center", ha="right")
fig.savefig(str(PATHS.FARMMAP_OUT / "figures" / "preprocess_v2.png"), dpi=150, facecolor=SURF, bbox_inches="tight", pad_inches=.2)
