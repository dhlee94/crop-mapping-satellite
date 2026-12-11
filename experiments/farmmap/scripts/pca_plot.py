"""팜맵 논/밭 특징 PCA: 2025 vs 2026 에서 두 클래스의 경계가 좋아졌는지 본다.

- 지역·연도별로 특징(월별 밴드 중앙값 등)을 표준화 -> PCA (연도별로 따로 적합: 두 해의 관측 조건이 달라 같은 축을 쓰기 어려움)
- 점 색 = 그 해 DB 의 라벨. 라벨이 바뀐 필지는 검은 테두리로 표시.
- 분리도 수치 (같은 절차를 두 해에 동일 적용):
    silhouette (표준화한 전체 특징 / PC1-2), PC1-2 에서 LDA 5-fold 정확도, PC1-2 클래스 중심 간 거리 / 클래스 내 표준편차
출력: OUT/pca_2025_vs_2026.png, OUT/pca_separability.csv
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

rcParams["font.family"] = "Noto Sans KR"
rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
NONG, BAT = "#1baf7a", "#eb6834"
REGIONS = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}


def separability(Xs, Z, y):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), size=min(4000, len(y)), replace=False)   # silhouette 는 O(n^2) -> 부분표본
    sil_all = silhouette_score(Xs[idx], y[idx])
    sil_pc = silhouette_score(Z[idx], y[idx])
    lda = cross_val_score(LinearDiscriminantAnalysis(), Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    a, b = Z[y == "논"], Z[y == "밭"]
    d = np.linalg.norm(a.mean(0) - b.mean(0))
    spread = np.sqrt((a.var(0).sum() + b.var(0).sum()) / 2)
    return dict(silhouette_all=sil_all, silhouette_pc12=sil_pc, lda_acc_pc12=lda, center_dist_over_spread=d / spread)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(PATHS.FARMMAP_OUT / "results"))
    a = ap.parse_args()
    res = Path(a.res)
    meta = pd.read_csv(res / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), facecolor=SURF)
    rows = []
    for r, (reg, reg_kr) in enumerate(REGIONS.items()):
        m = meta[meta["region"] == reg_kr].sort_values("field_id").reset_index(drop=True)
        for c, year in enumerate((2025, 2026)):
            X = pd.read_csv(res / f"feature_matrix_{reg}_{year}.csv", dtype={"field_id": str}, encoding="utf-8-sig")
            X = X.set_index("field_id").loc[m["field_id"]].drop(columns=["n_obs"])
            y = m[f"label_{year}"].to_numpy()
            Xs = StandardScaler().fit_transform(X.to_numpy(float))
            pca = PCA(n_components=2, random_state=0)
            Z = pca.fit_transform(Xs)
            sep = separability(Xs, Z, y)
            sep_u = separability(Xs[m.label_changed.to_numpy() == 0], Z[m.label_changed.to_numpy() == 0],
                                 y[m.label_changed.to_numpy() == 0])
            rows.append({"region": reg_kr, "year": year, "n": len(y), "var_pc1": pca.explained_variance_ratio_[0],
                         "var_pc2": pca.explained_variance_ratio_[1], **sep,
                         **{f"{k}_unchanged_only": v for k, v in sep_u.items()}})
            ax = axs[r, c]
            ax.set_facecolor(SURF)
            order = np.random.default_rng(1).permutation(len(y))       # 겹침 편향 방지용 무작위 순서
            col = np.where(y == "논", NONG, BAT)
            ax.scatter(Z[order, 0], Z[order, 1], c=col[order], s=5, alpha=.45, linewidths=0, rasterized=True)
            ch = m.label_changed.to_numpy() == 1
            ax.scatter(Z[ch, 0], Z[ch, 1], c=col[ch], s=26, alpha=.95, edgecolors=INK, linewidths=.7, zorder=3)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color=GRID, lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=SEC)
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.0f}%)", color=SEC)
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.0f}%)", color=SEC)
            ax.set_title(f"{reg_kr} {year}   silhouette {sep['silhouette_pc12']:.3f} · LDA {sep['lda_acc_pc12'] * 100:.1f}%",
                         color=INK, fontsize=12, loc="left", fontweight="bold")
    h = [plt.Line2D([], [], marker="o", ls="", color=NONG, label="논"),
         plt.Line2D([], [], marker="o", ls="", color=BAT, label="밭"),
         plt.Line2D([], [], marker="o", ls="", mfc="#ddd", mec=INK, label="논/밭 라벨이 바뀐 필지")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, labelcolor=SEC)
    fig.suptitle("특징 공간(PCA)에서 논/밭 분리: 2025 vs 2026", color=INK, fontsize=14, x=.01, ha="left")
    fig.tight_layout(rect=(0, .04, 1, .96))
    fig.savefig(res / "pca_2025_vs_2026.png", dpi=150, facecolor=SURF)
    out = pd.DataFrame(rows)
    out.to_csv(res / "pca_separability.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(out.round(4).T.to_string())


if __name__ == "__main__":
    main()
