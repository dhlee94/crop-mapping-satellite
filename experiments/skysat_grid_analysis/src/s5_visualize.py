"""5) SkySat RGB 위에 [필지 경계 + 3/10/20/30m 격자] 오버레이. 셀 안: 필지 점유율(%), 굵은 테두리=추출 포함 셀."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import box as shapely_box
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from shapely import wkt

sys.path.insert(0, str(Path(__file__).parent))
import config as C

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
PURE = 0.95


CLS_COLOR = {"밭": "#e69f00", "논": "#0072b2", "시설": "#cc79a7", "과수": "#009e73", "인삼": "#7b3294", "비경지": "#555555"}


def field_label_text(fid):
    """'FarmMap 2026: 밭 (2025: 밭)' 형태. 2026=CLSF_NM, 2025=farmmap_fields_meta.csv label_2025(논/밭만 있음)"""
    global _LBL
    if "_LBL" not in globals() or _LBL is None:
        import geopandas as gpd
        g = gpd.read_file(C.AOIS["anseong_seoun"][1], ignore_geometry=True)
        meta = pd.read_csv(C.FARMMAP_WORK / "farmmap_fields_meta.csv", encoding="utf-8-sig", dtype=str).set_index("field_id")
        _LBL = {}
        for r in g.itertuples():
            l25 = meta.label_2025.get(str(r.UID), "?")
            _LBL[str(r.ID)] = f"FarmMap 2026: {r.CLSF_NM} (2025: {l25})"
    return _LBL.get(str(fid), "라벨 없음")


_LBL = None


def load_neighbors():
    import geopandas as gpd
    g = gpd.read_file(C.AOIS["anseong_seoun"][1]).to_crs(C.UTM_EPSG)
    g["ID"] = g["ID"].astype(str)
    return g[["ID", "CLSF_NM", "geometry"]]


def draw_neighbors(ax, nb, fid, g):
    from matplotlib.patches import Polygon as MplPoly
    x0, y0, x1, y1 = g.bounds
    sub = nb.iloc[list(nb.sindex.query(shapely_box(x0 - 60, y0 - 60, x1 + 60, y1 + 60)))]
    for r in sub.itertuples():
        if r.ID == fid:
            continue
        col = CLS_COLOR.get(r.CLSF_NM, "#999999")
        for poly in (r.geometry.geoms if r.geometry.geom_type == "MultiPolygon" else [r.geometry]):
            ax.add_patch(MplPoly(np.array(poly.exterior.coords), closed=True, facecolor=col, alpha=0.30, edgecolor=col, lw=1.0, zorder=1))


def draw(ax, z, cells, res, fid, met, nbrs=None):
    rgba, b, g = z["rgba"], z["bounds"], wkt.loads(str(z["geom"]))
    ext = (b[0], b[2], b[1], b[3])
    img = np.transpose(rgba[:3], (1, 2, 0)).astype(float) / 255
    img[rgba[3] == 0] = 0.88  # 클립 밖(데이터 없음)은 회색
    ax.imshow(img, extent=ext, origin="upper", interpolation="nearest")
    if nbrs is not None:
        draw_neighbors(ax, nbrs, fid, g)
    gx0, gy0, gx1, gy1 = g.bounds
    pad = 15 + res * 0.7
    ax.set_xlim(gx0 - pad, gx1 + pad); ax.set_ylim(gy0 - pad, gy1 + pad)
    xs, ys = g.exterior.xy
    ax.plot(xs, ys, color="yellow", lw=1.6, zorder=5)
    w = res * 0.98
    patches, fc = [], []
    for r in cells.itertuples():
        patches.append(Rectangle((r.cx - res / 2, r.cy - res / 2), res, res))
        fc.append(plt.cm.RdYlGn_r(1 - r.cov) if r.cov > 0 else (1, 1, 1, 0))
    pc = PatchCollection(patches, facecolor=[(c[0], c[1], c[2], 0.40 if r.cov > 0 else 0) for c, r in zip(fc, cells.itertuples())],
                         edgecolor="white", linewidth=0.5, zorder=3)
    ax.add_collection(pc)
    lab = cells[cells.label]
    ax.add_collection(PatchCollection([Rectangle((r.cx - res / 2, r.cy - res / 2), res, res) for r in lab.itertuples()],
                                      facecolor="none", edgecolor="cyan", linewidth=1.4, zorder=4))
    span = max(gx1 - gx0, gy1 - gy0) + 2 * pad
    fs = np.clip(res / span * 60, 4, 11)
    for r in cells.itertuples():
        if r.cov > 0 and res / span > 0.045:
            ax.text(r.cx, r.cy, f"{r.cov * 100:.0f}", ha="center", va="center", fontsize=fs, color="black", zorder=6,
                    fontweight="bold" if r.cov >= PURE else "normal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{res}m 격자 | 포함 {met.n_label}셀 · 순수 {met.n_pure} · 혼합 {met.n_mixed}\n"
                 f"혼합셀에 놓인 필지면적 {met.area_in_mixed * 100:.0f}% · 포함셀 면적/필지 {met.label_area_ratio:.2f}배", fontsize=9)


def main():
    exact = "--exact" in sys.argv
    sfx = "_exact" if exact else ""
    figdir = C.RESULTS / (("figures_exact" if exact else "figures") + C._S)
    figdir.mkdir(exist_ok=True)
    m = pd.read_csv(C.OUT / f"field_metrics{sfx}.csv", encoding="utf-8-sig", dtype={"fid": str})
    cells = pd.read_csv(C.OUT / f"cells{sfx}.csv", dtype={"fid": str})
    base = m[m.res == 10].set_index("fid")
    pick = []
    for st, n in (("small", 3), ("irregular", 3), ("random", 2)):
        d = base[base.stratum == st]
        pick += list(d.sort_values("area_m2").iloc[np.linspace(0, len(d) - 1, n).astype(int)].index)
    for fid in pick:
        z = np.load(C.OUT / "cache" / f"{fid}.npz", allow_pickle=True)
        fig, axes = plt.subplots(2, 2, figsize=(13, 13))
        for ax, res in zip(axes.ravel(), C.GRID_SIZES):
            met = m[(m.fid == fid) & (m.res == res)].iloc[0]
            draw(ax, z, cells[(cells.fid == fid) & (cells.res == res)], res, fid, met)
        b = base.loc[fid]
        fig.suptitle(f"필지 {fid} · {field_label_text(fid)} · ({b.stratum}) 면적 {b.area_m2:.0f} m² · 컴팩트니스 {b.compact:.2f}\n"
                     "SkySat RGB (0.5m) | 노란선: 필지 경계 | 숫자: 셀 내 필지 점유율(%) | 하늘색 테두리: 기존 로직이 추출에 포함한 셀 (≤10m 중심점, >10.5m all_touched)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(figdir / f"grid_{b.stratum}_{fid}.png", dpi=130)
        plt.close(fig)
        print("saved", fid, b.stratum)
    # 10m vs 3m 나란히 (요청 핵심)
    for fid in pick:
        z = np.load(C.OUT / "cache" / f"{fid}.npz", allow_pickle=True)
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
        for ax, res in zip(axes, (10, 3)):
            draw(ax, z, cells[(cells.fid == fid) & (cells.res == res)], res, fid, m[(m.fid == fid) & (m.res == res)].iloc[0])
        fig.suptitle(f"필지 {fid} · {field_label_text(fid)}", fontsize=12)
        fig.tight_layout()
        fig.savefig(figdir / f"side_by_side_10m_3m_{fid}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
