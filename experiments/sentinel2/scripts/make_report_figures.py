"""리포트/PPT 용 그림 4~9 (PNG). 실행: python experiments/sentinel2/scripts/make_report_figures.py"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xgb_gdd_axis as ax
base = ax.base
OUT = PATHS.S2_REPORT_FIGURES; OUT.mkdir(parents=True, exist_ok=True)
RES = PATHS.S2_RESULTS_DIR / "xgb_gdd_split"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C_CAL, C_G10, C_G5, C_ADD = "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"   # validate_palette.js 통과, 연한 색은 직접 값 라벨로 보완
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})

def style(ax_, ygrid=True):
    for s in ("top", "right", "left"): ax_.spines[s].set_visible(False)
    ax_.spines["bottom"].set_color(GRID)
    ax_.tick_params(axis="y", length=0, colors=MUTED, labelsize=10); ax_.tick_params(axis="x", length=0, colors=INK2, labelsize=10.5)
    if ygrid: ax_.grid(True, axis="y", color=GRID, lw=1)
    ax_.set_axisbelow(True)

def head(fig, title, sub, top=0.97):
    fig.text(0.04, top, title, fontsize=16, fontweight="bold", color=INK, va="top")
    fig.text(0.04, top - 0.065, sub, fontsize=10.5, color=INK2, va="top")

def bars(ax_, xs, vals, colors, w=0.62, fmt="{:.2f}", labels=True):
    b = ax_.bar(xs, vals, width=w, color=colors, edgecolor=SURFACE, linewidth=2, zorder=3)
    if labels:
        for x, v in zip(xs, vals): ax_.text(x, v + 0.015, fmt.format(v), ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
    return b

# ---- 4. 평가 방식이 점수를 좌우 ---------------------------------------------------
def fig4():
    fig, a = plt.subplots(figsize=(8.6, 5.6)); style(a)
    xs = np.array([0, 1]); w = 0.34
    acc, f1 = [0.975, 0.639], [0.971, 0.302]
    bars(a, xs - w / 2 - 0.01, acc, [C_CAL] * 2, w=w); bars(a, xs + w / 2 + 0.01, f1, ["#8fb7ea"] * 2, w=w)
    a.set_xticks(xs); a.set_xticklabels(["필지 무작위 5-fold", "지역 단위 검증 (31개 지역 하나씩 제외)"])
    a.set_ylim(0, 1.12); a.set_yticks([0, .25, .5, .75, 1])
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_CAL), plt.Rectangle((0, 0), 1, 1, color="#8fb7ea")], labels=["정확도", "macro-F1"], frameon=False, loc="upper right", fontsize=10, labelcolor=INK2)
    head(fig, "같은 모델이라도 평가 방식에 따라 macro-F1이 0.97에서 0.30으로 달라진다", "달력 15일 축 + XGBoost, 작물 5종. 작물이 특정 지역에 몰려 있어(양파는 고흥, 마늘 97%는 의성) 지역 검증이 어렵다")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.12); fig.savefig(OUT / "fig4_eval_protocol.png", dpi=170)

# ---- 5. 시간축 x 평가방식 --------------------------------------------------------
def fig5():
    fig, a = plt.subplots(figsize=(9.2, 5.6)); style(a)
    axes = ["달력", "GDD10", "GDD5"]; cols = [C_CAL, C_G10, C_G5]
    kf, lo = [0.971, 0.979, 0.981], [0.302, 0.183, 0.245]
    x1, x2 = np.arange(3), np.arange(3) + 4.0
    bars(a, x1, kf, cols, w=0.7, fmt="{:.3f}"); bars(a, x2, lo, cols, w=0.7, fmt="{:.3f}")
    a.set_xticks(list(x1) + list(x2)); a.set_xticklabels(axes * 2)
    a.text(1, -0.14, "필지 무작위 5-fold", ha="center", fontsize=11.5, color=INK, fontweight="bold", transform=a.get_xaxis_transform())
    a.text(5, -0.14, "지역 단위 검증 (LORO)", ha="center", fontsize=11.5, color=INK, fontweight="bold", transform=a.get_xaxis_transform())
    a.set_ylim(0, 1.12); a.set_ylabel("macro-F1", color=INK2, fontsize=10.5)
    head(fig, "5-fold에서는 GDD가 앞서지만, 지역을 나누면 달력이 앞선다", "XGBoost, 작물 5종, macro-F1. GDD 축의 이득은 지역을 나누면 사라지고 오히려 뒤집힌다")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.2); fig.savefig(OUT / "fig5_cv_vs_loro.png", dpi=170)

# ---- 6. 지문 히트맵 --------------------------------------------------------------
def fig6():
    regions = ["전남 해남군", "전남 무안군", "전북 고창군", "전북 군산시", "전남 화순군", "전남 나주시", "전남 장흥군", "충남 당진시"]
    cols = ["field_id", "crop", "region", "strategy", "date", "valid_frac", *base.INDICES]
    df = pd.read_parquet(base.SRC, columns=cols)
    for c in ["strategy", "crop", "field_id", "region"]: df[c] = df[c].astype(str)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize(); df = df[df.region.isin(regions)]
    meta = df.drop_duplicates("field_id").set_index("field_id").region
    cal = base.build_features(df, "area"); g5 = ax.build_gdd_features(df, "area", 5, 160.0, regions=regions)
    idx = base.INDICES[0]
    def cover(f, pref):
        cs = [c for c in f.columns if c.startswith(idx + pref)]
        m = f[cs].notna().astype(float).join(meta).groupby("region").mean()
        m.columns = [int(c.split(pref)[1]) for c in cs]; return m.loc[regions]
    cc, cg = cover(cal, "_b"), cover(g5, "_g")
    fig = plt.figure(figsize=(11.5, 7.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.001, 0.05], hspace=0.6, wspace=0.05, left=0.07, right=0.93, top=0.83, bottom=0.08)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]; cax = fig.add_subplot(gs[:, 2])
    cmap = LinearSegmentedColormap.from_list("c", ["#f1f6fd", "#2a78d6", "#123a73"])
    labs = [r.split()[1] for r in regions]
    for a, m, t, xl in [(axs[0], cc, "달력 15일 구간: 모든 지역이 같은 구간까지 채워진다", "구간 번호 (15일 단위)"), (axs[1], cg, "GDD5 구간: 지역마다 닿는 마지막 구간이 달라진다 (구간 26은 해남만)", "구간 번호 (GDD5 160°C·일 단위)")]:
        a.imshow(m.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=1)
        a.set_yticks(range(len(labs))); a.set_yticklabels(labs, fontsize=10, color=INK2)
        a.set_xticks(range(0, m.shape[1], 2)); a.set_xticklabels(list(m.columns)[::2], fontsize=9.5, color=MUTED)
        a.set_title(t, loc="left", fontsize=11.5, color=INK, pad=8); a.set_xlabel(xl, fontsize=9.5, color=INK2)
        for sp in a.spines.values(): sp.set_visible(False)
        a.tick_params(length=0)
    c26 = list(cg.columns).index(26)
    axs[1].add_patch(plt.Rectangle((c26 - 0.5, -0.5), 1, len(regions), fill=False, ec=C_G10, lw=2.4))
    for i, r in enumerate(regions):
        axs[1].text(cg.shape[1] - 0.3, i, f"{cg.iloc[i, c26]:.0%}", va="center", fontsize=9.5, color=INK, fontweight="bold" if i == 0 else None)
    axs[1].text(cg.shape[1] - 0.3, -0.95, "구간 26", fontsize=9, color=C_G10, fontweight="bold")
    axs[1].set_xlim(-0.5, cg.shape[1] + 1.2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=cmap), cax=cax); cb.set_label("해당 구간에 값이 있는 필지 비율", fontsize=9.5, color=INK2); cb.outline.set_visible(False)
    head(fig, "GDD 구간은 비어 있는 위치만으로 지역을 알려 준다", "서남해안 그룹 8개 지역, NDVI 기준. 진할수록 해당 구간에 관측값이 있는 필지가 많다 (구간 번호는 0부터). 오른쪽 숫자 = 구간 26 값이 있는 필지 비율", top=0.985)
    fig.savefig(OUT / "fig6_fingerprint_heatmap.png", dpi=170)
    print("bin26 fraction:", cg.iloc[:, c26].round(3).to_dict())

# ---- 7. 제거 실험 ----------------------------------------------------------------
def fig7():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.6), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.35)); style(a); style(b, ygrid=False)
    names = ["GDD5\n(전체 구간)", "GDD5\n구간 26 이상 제거", "달력\n(참고)"]
    vals = [0.262, 0.743, 0.862]
    bars(a, range(3), vals, [C_G5, C_G5, C_CAL], fmt="{:.3f}"); a.patches[1].set_alpha(0.55)
    a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=10); a.set_ylim(0, 1.1); a.set_ylabel("평가 지역 정확도", color=INK2, fontsize=10.5)
    cats = ["벼", "콩", "배추", "마늘"]; rows = {"실제": [620, 220, 0, 0], "GDD5 전체 구간": [0, 840, 0, 0], "구간 26 이상 제거": [699, 129, 9, 3]}
    pal = {"벼": "#2a78d6", "콩": "#eb6834", "배추": "#1baf7a", "마늘": "#e87ba4"}
    for i, (k, v) in enumerate(rows.items()):
        left = 0
        for c, n in zip(cats, v):
            if n: b.barh(i, n, left=left, color=pal[c], edgecolor=SURFACE, linewidth=2, height=0.6)
            if n >= 100: b.text(left + n / 2, i, f"{c} {n}", ha="center", va="center", fontsize=10, color="white", fontweight="bold")
            left += n
    b.set_yticks(range(3)); b.set_yticklabels(list(rows), fontsize=10.5, color=INK2); b.invert_yaxis(); b.set_xlim(0, 880); b.set_xlabel("평가 필지 수 (840개)", color=INK2, fontsize=10)
    fig.text(0.97, 0.06, "배추 9·마늘 3은 막대가 얇아 라벨 생략", ha="right", fontsize=8.5, color=MUTED)
    head(fig, "구간 26 이상만 지워도 정확도가 0.26에서 0.74로 돌아온다", "학습 해남·무안·고창 → 평가 군산·화순·나주·장흥·당진, 시드 0. 전체 구간 모델은 평가 필지를 전부 콩으로 예측했다")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.17); fig.savefig(OUT / "fig7_ablation.png", dpi=170)

# ---- 8. 분할별 점도표 ------------------------------------------------------------
def strip(a, df, order, colors, title):
    style(a)
    rng = np.random.default_rng(0)
    for i, k in enumerate(order):
        v = df[df.key == k].macroF1.to_numpy()
        a.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=46, color=colors[k], edgecolor=SURFACE, linewidth=1.5, alpha=0.85, zorder=3)
        m = v.mean(); a.plot([i - 0.32, i + 0.32], [m, m], color=INK, lw=2.4, zorder=4)
        a.text(i, 1.025, f"{m:.3f}", ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")
    a.set_xticks(range(len(order))); a.set_xticklabels([LAB[k] for k in order], fontsize=9.5)
    a.set_ylim(0.1, 1.1); a.set_title(title, loc="left", fontsize=11.5, color=INK, pad=24)
LAB = {"calendar": "달력", "gdd10": "GDD10", "gdd10_common": "GDD10\n공통", "gdd5": "GDD5", "gdd5_common": "GDD5\n공통", "cal+cum10": "달력+\n누적GDD", "cal+inc10": "달력+\n구간GDD"}
COL = {"calendar": C_CAL, "gdd10": C_G10, "gdd10_common": C_G10, "gdd5": C_G5, "gdd5_common": C_G5, "cal+cum10": C_ADD, "cal+inc10": C_ADD}
def fig8():
    sc = pd.read_csv(RES / "results_samecrop.csv").rename(columns={"time_axis": "key"}).groupby(["train", "key"], as_index=False).macroF1.mean()
    ad = pd.read_csv(RES / "results_addon.csv"); ad = ad[(ad.model == "xgb") & ad.features.isin(["cal+cum10", "cal+inc10"])].rename(columns={"features": "key"}).groupby(["train", "key"], as_index=False).macroF1.mean()
    A = pd.concat([sc, ad]); gr = pd.read_csv(RES / "results_group.csv").rename(columns={"features": "key"}); gr["train"] = gr.train + ">" + gr.test.astype(str)
    B = gr.groupby(["train", "key"], as_index=False).macroF1.mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.12), sharey=True)
    oa = ["calendar", "gdd10", "gdd10_common", "gdd5", "gdd5_common", "cal+cum10"]; ob = ["calendar", "gdd10", "gdd10_common", "gdd5", "gdd5_common", "cal+cum10", "cal+inc10"]
    strip(a, A, oa, COL, "같은 작물 지역끼리 14개 분할 (연천·이천·화순·나주)"); strip(b, B, ob, COL, "권역 홀드아웃 9개 분할 (군집 2·3·4)")
    a.set_ylabel("분할별 macro-F1 (벼·콩)", color=INK2, fontsize=10.5); b.tick_params(axis="y", labelleft=False)
    head(fig, "어떤 지역 분할에서도 GDD 단독 축은 달력을 넘지 못했다", "점 = 분할 하나(시드 평균), 검은 선·숫자 = 평균. XGBoost. 달력에 GDD를 더해도 평균은 거의 같다 (+0.001, +0.006)")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.14); fig.savefig(OUT / "fig8_split_dots.png", dpi=170)

# ---- 9. 모델 비교 ----------------------------------------------------------------
def fig9():
    fig, a = plt.subplots(figsize=(9.4, 5.6)); style(a)
    models = ["XGBoost", "RandomForest", "LogReg"]
    data = {"달력": ([0.866, 0.851, 0.776], C_CAL), "GDD10": ([0.799, 0.759, 0.758], C_G10), "GDD5": ([0.705, 0.758, 0.587], C_G5)}
    w = 0.26
    for j, (k, (v, c)) in enumerate(data.items()):
        x = np.arange(3) + (j - 1) * (w + 0.015)
        a.bar(x, v, width=w, color=c, edgecolor=SURFACE, linewidth=2, zorder=3, label=k)
        for xi, vi in zip(x, v): a.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")
    a.set_xticks(range(3)); a.set_xticklabels(models, fontsize=11); a.set_ylim(0, 1.05); a.set_ylabel("macro-F1 (벼·콩, 14개 분할 평균)", color=INK2, fontsize=10.5)
    a.legend(frameon=False, ncols=3, loc="upper right", fontsize=10.5, labelcolor=INK2)
    head(fig, "모델을 바꿔도 달력 축이 가장 안정적이다", "같은 작물 지역끼리 14개 분할. RF·LogReg 는 결측을 중앙값으로 대치. LogReg 는 분할별 편차가 매우 크다")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.1); fig.savefig(OUT / "fig9_models.png", dpi=170)

if __name__ == "__main__":
    for f in (fig4, fig5, fig6, fig7, fig8, fig9): f(); print("ok", f.__name__, flush=True)
