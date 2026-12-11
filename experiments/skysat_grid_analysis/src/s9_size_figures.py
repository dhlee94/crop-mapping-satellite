"""9) (옵션 --exact: 정확한 면적 교차 결과 사용, 출력은 figures_exact/) 필지 크기 등급(소/중/대 = 60필지 면적 3분위) 별 10장씩, 2x2(3/10/20/30m) 오버레이 저장.
figures/size_소|중|대/NN_<면적>m2_<fid>.png  + figures/size_index.csv"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config as C
from s5_visualize import field_label_text, draw, load_neighbors, CLS_COLOR


def main():
    exact = "--exact" in sys.argv
    sfx = "_exact" if exact else ""
    ctx = "--context" in sys.argv
    figdir = C.RESULTS / ("figures_exact" if exact else "figures") / ""
    figdir = C.RESULTS / (("figures_exact" if exact else "figures") + C._S + ("_context" if ctx else ""))
    nb = load_neighbors() if ctx else None
    figdir.mkdir(exist_ok=True)
    m = pd.read_csv(C.OUT / f"field_metrics{sfx}.csv", encoding="utf-8-sig", dtype={"fid": str})
    cells = pd.read_csv(C.OUT / f"cells{sfx}.csv", dtype={"fid": str})
    base = m[m.res == 10].drop_duplicates("fid").sort_values("area_m2").reset_index(drop=True)
    third = len(base) // 3
    base["size"] = ["소"] * third + ["중"] * third + ["대"] * (len(base) - 2 * third)
    rows = []
    for sz in ("소", "중", "대"):
        d = base[base["size"] == sz].reset_index(drop=True)
        pick = d.iloc[np.linspace(0, len(d) - 1, 10).round().astype(int)]
        out = figdir / f"size_{sz}"
        out.mkdir(exist_ok=True)
        for n, b in enumerate(pick.itertuples(), 1):
            z = np.load(C.OUT / "cache" / f"{b.fid}.npz", allow_pickle=True)
            fig, axes = plt.subplots(2, 2, figsize=(13, 13))
            for ax, res in zip(axes.ravel(), C.GRID_SIZES):
                draw(ax, z, cells[(cells.fid == b.fid) & (cells.res == res)], res, b.fid,
                     m[(m.fid == b.fid) & (m.res == res)].iloc[0], nbrs=nb)
            fig.suptitle(f"[{sz}] 필지 {b.fid} · {field_label_text(b.fid)} · 면적 {b.area_m2:.0f} m² · 컴팩트니스 {b.compact:.2f}\n"
                         "노란선: 필지 경계 | 숫자: 셀 내 필지 점유율(%)" + (" (정확한 면적 교차)" if exact else " (S2 서브픽셀 근사)") + " | 하늘색 테두리: 추출 포함 셀", fontsize=11)
            if ctx:
                from matplotlib.patches import Patch
                fig.legend(handles=[Patch(facecolor=c, alpha=0.5, edgecolor=c, label=k) for k, c in CLS_COLOR.items()],
                           loc="lower center", ncol=6, title="이웃 필지 (FarmMap 2026 분류, 영상 아님)", fontsize=10)
            fig.tight_layout(rect=(0, 0.04 if ctx else 0, 1, 0.95))
            p = out / f"{n:02d}_{b.area_m2:.0f}m2_{b.fid}.png"
            fig.savefig(p, dpi=110)
            plt.close(fig)
            rows.append(dict(size=sz, n=n, fid=b.fid, area_m2=round(b.area_m2), compact=round(b.compact, 2), label=field_label_text(b.fid), file=str(p.relative_to(C.ROOT))))
    idx = pd.DataFrame(rows)
    idx.to_csv(figdir / "size_index.csv", index=False, encoding="utf-8-sig")
    print(base.groupby("size").area_m2.agg(["count", "min", "max"]).round(0))
    print(idx.groupby("size").area_m2.agg(["count", "min", "max"]))


if __name__ == "__main__":
    main()
