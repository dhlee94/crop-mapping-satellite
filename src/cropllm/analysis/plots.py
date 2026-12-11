"""그림 함수 (LLM 호출 없음).

  plot_season_curves(stage1, crops, out)   1단계가 잡은 시즌 구간을 곡선 위에 겹쳐 그림 (작물별 열)
  plot_eval_figures(results_dir, out_dir)  초기 PlanetScope 평가(eval_*.csv)의 곡선 + 예측 날짜 그림, 조건별 예측 격자
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_season_curves(stage1: str | Path | dict, crops=("콩", "벼"), out: str | Path = "season_curves.png",
                       series=("ndvi", "ndre"), max_fields: int = 5) -> None:
    """1단계 결과(JSON 경로 또는 dict)의 필지 곡선 + 시즌 구간(색 영역) + 최성기(점선). 열 = 작물, 행 = 필지."""
    import matplotlib.dates as mdates
    from ..evaluation.common import build_obs

    plt = _mpl()
    data = stage1 if isinstance(stage1, dict) else json.loads(Path(stage1).read_text(encoding="utf-8"))
    obs = build_obs(data["config"])
    shade = ["#9ecae1", "#fdd0a2", "#c7e9c0", "#d4b9da"]
    fids = {c: [f for f, r in data["results"].items() if r["truth"] == c][:max_fields] for c in crops}
    nrow = max(len(v) for v in fids.values())
    fig, axes = plt.subplots(nrow, len(crops), figsize=(6.5 * len(crops), 2.6 * nrow), sharex=True, sharey=True, squeeze=False)
    for j, crop in enumerate(crops):
        for i, fid in enumerate(fids[crop]):
            ax = axes[i][j]
            ss = {k: obs[k][obs[k].field_id == fid].sort_values("date") for k in series if k in obs}
            first = next(iter(ss.values()))
            for k, se in enumerate(data["results"][fid]["seasons"]):
                a, b = pd.Timestamp(se["sos"] or first.date.min()), pd.Timestamp(se["eos"] or first.date.max())
                ax.axvspan(a, b, color=shade[k % 4], alpha=0.55, lw=0)
                if se["mos"]:
                    ax.axvline(pd.Timestamp(se["mos"]), color="#555", lw=1, ls="--")
            for k, col in zip(ss, ("#1f5f2e", "#b5651d", "#2a78d6")):
                ax.plot(ss[k].date, ss[k].value, color=col, lw=1.5, marker="o" if k == series[0] else None, ms=2.5, label=k.upper())
            ax.set_title(f"{crop}  {fid.split(':')[1]}", fontsize=10, loc="left")
            ax.grid(alpha=0.25)
            ax.set_ylim(0, 1)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0][0].legend(loc="upper left", fontsize=8)
    fig.suptitle("필지 곡선 + 1단계 시즌 구간 (색 영역, 점선 = 최성기)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=110)
    print("saved", out)


def plot_eval_figures(results_dir: str | Path = "results", out_dir: str | Path | None = None) -> None:
    """초기 평가 결과 그래프 2종: fig_curves.png (필지 곡선 + 모델 예측 날짜), fig_grid.png (조건별 작물 예측 격자).
    results_dir 에 eval_anthropic.csv, eval_gemini.csv, eval_region.csv, eval_extra_*.csv 가 있어야 한다."""
    from cropphen import load_obs

    plt = _mpl()
    rd_dir, out_dir = Path(results_dir), Path(out_dir or results_dir)
    INK, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    CROPS = ["콩", "벼", "마늘", "양파"]
    SON, PRO = "anthropic:claude-sonnet-5-5", "gemini:gemini-2.5-pro"

    def rd(name):
        return pd.read_csv(rd_dir / name, encoding="utf-8-sig")

    runs = {"지역 없음": pd.concat([rd("eval_anthropic.csv"), rd("eval_gemini.csv")]),
            "지역": rd("eval_region.csv"), "+NDVI": rd("eval_extra_ndvi.csv"),
            "+PRI": rd("eval_extra_pri.csv"), "+NDVI+PRI": rd("eval_extra_ndvi_pri.csv")}
    runs["지역 없음"] = runs["지역 없음"][runs["지역 없음"].model.isin([SON, PRO]) & runs["지역 없음"].pred.notna()]

    # 그림 1: 곡선 + 예측 날짜
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), facecolor=SURF, sharex=True)
    reg = runs["지역"]
    for ax, crop in zip(axs.flat, CROPS):
        obs = load_obs("ps", data_crop=crop)
        s = obs["sos"]
        fid = s[s.date.dt.year == 2026].groupby("field_id").size().idxmax()
        ax.set_facecolor(SURF)
        for role, col, lab in (("sos", BLUE, "MSAVI"), ("peak", MUTED, "NDRE")):
            g = obs[role][(obs[role].field_id == fid) & (obs[role].date.dt.year == 2026)].groupby("date").value.mean()
            ax.plot(g.index, g.values, color=col, lw=1.4 if role == "sos" else 1.0, alpha=1 if role == "sos" else .7, label=lab)
        for i, (m, col, lab) in enumerate(((SON, ORANGE, "Sonnet 5.5"), (PRO, AQUA, "Gemini 2.5 Pro"))):
            r = reg[(reg.model == m) & (reg.truth == crop)].iloc[0]
            for k, mk in (("sos", "^"), ("mos", "o"), ("eos", "v")):
                if pd.notna(r[k]):
                    ax.scatter(pd.Timestamp(r[k]), 0.06 + 0.07 * i, marker=mk, s=60, color=col, edgecolor=SURF, linewidth=1.5,
                               zorder=3, label=lab if k == "sos" else None)
        ax.set_title(f"{crop}  ({fid.split(':')[0]})", loc="left", color=INK, fontsize=11)
        ax.set_ylim(0, 1)
        ax.grid(color=GRID, lw=.7)
        ax.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
    h, l = axs.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, labelcolor=MUTED, fontsize=9)
    fig.suptitle("필지 관측 곡선과 LLM 예측 (△ SOS · ○ MOS · ▽ EOS, 지역 정보 포함 실행)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, .05, 1, .96))
    fig.savefig(out_dir / "fig_curves.png", dpi=130)
    plt.close(fig)

    # 그림 2: 조건 x 작물 예측 격자
    rows = [(m, v) for m in (SON, PRO) for v in runs]
    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor=SURF)
    ax.set_facecolor(SURF)
    for y, (m, v) in enumerate(rows):
        d = runs[v][runs[v].model == m].set_index("truth")
        for x, crop in enumerate(CROPS):
            ok, pred = bool(d.loc[crop, "correct"]), d.loc[crop, "pred"]
            ax.add_patch(plt.Rectangle((x + .04, y + .04), .92, .92, color="#c9ead9" if ok else "#f4d9d0", lw=0))
            ax.text(x + .5, y + .5, f"{'O' if ok else 'X'} {pred}", ha="center", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, 4)
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([i + .5 for i in range(4)], [f"정답: {c}" for c in CROPS], color=MUTED)
    ax.xaxis.tick_top()
    ax.set_yticks([i + .5 for i in range(len(rows))], [f"{'Sonnet 5.5' if m == SON else 'Gemini Pro'} · {v}" for m, v in rows],
                  color=MUTED, fontsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(len(rows) / 2, color=SURF, lw=6)
    ax.set_title("작물 분류: 조건별 예측 (필지 4개 · 1회 실행)", loc="left", color=INK, fontsize=12, pad=28)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_grid.png", dpi=130)
    plt.close(fig)
    print("saved", out_dir / "fig_curves.png", out_dir / "fig_grid.png")
