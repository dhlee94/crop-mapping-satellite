"""그림 (matplotlib). 팔레트는 검증된 범주형 슬롯 1~5, 범례를 항상 붙인다."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from groups import SEASON_ORDER, STAT_ORDER  # noqa: E402

CROP_COLOR = {"벼": "#2a78d6", "콩": "#eb6834", "배추": "#1baf7a", "마늘": "#eda100", "양파": "#e87ba4"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
STATUS_COLOR = {"confirmed": "#2a78d6", "tentative": "#eda100", "rejected": "#c3c2b7"}


def style():
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#c3c2b7", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def fig_top_features(per_class: pd.DataFrame, path, top=25, title=""):
    t = per_class.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.32 * top + 1.6), constrained_layout=True)
    left = np.zeros(len(t))
    for c in per_class.columns:
        ax.barh(t.index, t[c], left=left, color=CROP_COLOR.get(c, MUTED), label=c, zorder=3, height=0.7)
        left += t[c].to_numpy()
    ax.set_xlabel("평균 |SHAP| (작물별 누적, 로그 오즈)")
    ax.grid(axis="y", visible=False)
    ax.set_title(title or f"TreeSHAP 상위 {top} 변수", loc="left", fontsize=13, color=INK)
    ax.legend(ncol=5, frameon=False, loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_group_bars(tables: dict[str, pd.Series], path, title=""):
    """tables: {'지수': Series, '계절': Series, '통계': Series} 묶음별 합계."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 4.4), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (name, s) in zip(axes, tables.items()):
        s = s[::-1]
        ax.barh(s.index.astype(str), s.to_numpy(), color="#2a78d6", zorder=3, height=0.65)
        for y, v in enumerate(s.to_numpy()):
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=9, color=INK2)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)
        ax.set_title(name, loc="left", color=INK)
        ax.set_xlabel("묶음 내 평균 |SHAP| 합")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_index_season_heatmap(imp: pd.Series, table: pd.DataFrame, path, indices, title=""):
    """지수 x 구간 중요도(대표값 feature 만) — 어느 시기의 어느 지수가 중요한가."""
    t = table.loc[imp.index]
    t = t[t.stat == "대표값"]
    M = (pd.DataFrame({"v": imp.loc[t.index], "i": t["index"], "b": t["bin"]})
         .pivot_table(index="i", columns="b", values="v", aggfunc="sum").reindex(indices))
    fig, ax = plt.subplots(figsize=(13, 4.6), constrained_layout=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#2a78d6", "#0d366b"])
    im = ax.imshow(M.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_yticks(range(len(M)), M.index)
    labs = t.drop_duplicates("bin").set_index("bin")["bin_label"]
    ax.set_xticks(range(M.shape[1]), [labs.get(b, b) for b in M.columns], rotation=70, fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="평균 |SHAP| 합")
    ax.set_title(title or "지수 × 15일 구간 중요도", loc="left", fontsize=13, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_beeswarm(shap: np.ndarray, X: pd.DataFrame, classes, overall_order, path, top=12, seed=0):
    """작물별 beeswarm. 색 = feature 값의 상대 순위(낮음 파랑 -> 높음 주황), x = 그 작물 쪽으로의 SHAP."""
    rng = np.random.default_rng(seed)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
    feats = list(overall_order[:top])
    fidx = [list(X.columns).index(f) for f in feats]
    Xr = X.rank(pct=True)
    fig, axes = plt.subplots(1, len(classes), figsize=(4.4 * len(classes), 0.4 * top + 2), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for k, (ax, c) in enumerate(zip(axes, classes)):
        for row, (f, j) in enumerate(zip(feats, fidx)):
            sv = shap[:, k, j]
            ok = np.isfinite(sv)
            col = Xr[f].to_numpy()
            nan = ok & ~np.isfinite(col)
            y = row + rng.uniform(-0.28, 0.28, ok.sum())
            ax.scatter(sv[ok], y, c=np.where(np.isfinite(col[ok]), col[ok], 0.5), cmap=cmap, vmin=0, vmax=1, s=5, alpha=0.6, linewidths=0)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(top), feats)
        ax.set_ylim(top - 0.5, -0.5)
        ax.set_title(f"{c}", loc="left", color=INK)
        ax.set_xlabel("SHAP (이 작물 쪽 +)")
        ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=0.6, label="feature 값 (낮음 → 높음)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_boruta(res: pd.DataFrame, path, top=30):
    r = res.sort_values(["decision", "mean_importance"], ascending=[True, False])
    cnt = res.decision.value_counts()
    t = res[res.decision != "rejected"].sort_values("mean_importance", ascending=False).head(top)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.3 * max(top, 8) + 1.8), gridspec_kw={"width_ratios": [1, 1.6]},
                             constrained_layout=True)
    ax = axes[0]
    order = ["confirmed", "tentative", "rejected"]
    ax.bar(order, [int(cnt.get(o, 0)) for o in order], color=[STATUS_COLOR[o] for o in order], zorder=3)
    for i, o in enumerate(order):
        ax.text(i, cnt.get(o, 0), f"{int(cnt.get(o, 0))}", ha="center", va="bottom")
    ax.set_title(f"Boruta 판정 (전체 {len(res)}개, 반복 {res.attrs.get('n_iter_run', '?')}회)", loc="left", color=INK)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ax.barh(t.index, t.mean_importance, color=[STATUS_COLOR[d] for d in t.decision], zorder=3, height=0.7)
    ax.set_title("채택·미확정 변수의 평균 중요도 (상위)", loc="left", color=INK)
    ax.set_xlabel("평균 중요도 (" + str(res.attrs.get("importance", "gain")) + ")")
    ax.grid(axis="y", visible=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_ablation(abl: pd.DataFrame, path):
    a = abl[abl.kind != "all"].copy()
    kinds = list(dict.fromkeys(a.kind))
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.4 * len(kinds), 4.6), constrained_layout=True, squeeze=False)
    base = abl[abl.kind == "all"].macro_F1.iloc[0]
    for ax, k in zip(axes[0], kinds):
        t = a[a.kind == k].sort_values("delta")
        ax.barh(t.group.astype(str), t.delta, xerr=t.delta_std.fillna(0), color="#2a78d6", zorder=3, height=0.65,
                error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(k, loc="left", color=INK)
        ax.set_xlabel("Macro-F1 변화 (전체 대비)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"묶음 제거 실험 (전체 Macro-F1 {base:.4f}, 막대 = 변화량, 선 = 시드 표준편차)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)
