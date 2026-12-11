"""5) mean vs weighted_50 오차 차이가 큰 필지 진단 그림 (S2 3개 + PS 2개).
배경: SkySat 0.5m NDVI(GT) - SkySat RGB 는 이전 정리에서 삭제되어 추가 다운로드 없이 NDVI 로 대체.
격자: 실제 S2/PS 셀(점유율 라벨), 굵은 테두리 = 점유율>=50%(weighted_50 사용 셀), 점선 = all_touched 중 <50% 셀."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Polygon as MPoly, Rectangle
from rasterio.transform import Affine
from rasterio.warp import transform_geom
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).parent))
import config as C

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    D = pd.read_csv(C.OUT / "method_diff.csv", encoding="utf-8-sig", dtype={"fid": str})
    d = D[(D["index"] == "ndvi") & D["set"].isin(["S2", "PS"])].copy()
    d["a"] = d.d_mean_w50.abs()
    pick = pd.concat([d[d["set"] == "S2"].nlargest(3, "a"), d[d["set"] == "PS"].nlargest(2, "a")])
    L = pd.read_csv(C.OUT / "extract_long.csv", encoding="utf-8-sig", dtype={"fid": str})
    feats = {str(f["properties"]["ID"]): f for f in json.loads(C.FIELDS_GEOJSON.read_text(encoding="utf8"))["features"]}
    for k, r in enumerate(pick.itertuples(), 1):
        sens, fid = r.set, r.fid
        z = np.load(C.OUT / "cells" / f"{sens}_{fid}.npz")
        T = Affine(*z["T"])
        cov, valid, ndv = z["cov"], z["valid"], z["ndvi"]
        geom = feats[fid]["geometry"]
        if sens == "S2":
            geom = transform_geom("EPSG:4326", C.CRS, geom)
        g = shape(geom)
        # GT NDVI 배경 (센서 격자 좌표계로 재투영)
        with rasterio.open(C.GT_DIR / fid / "ndvi.tif") as s:
            gt = s.read(1)
            gb = s.bounds
            gtT = s.transform
            gcrs = s.crs
        from rasterio.warp import Resampling, reproject
        res = 0.5 if sens == "S2" else 0.000005
        x0, y0, x1, y1 = g.bounds
        pad = 0.15 * max(x1 - x0, y1 - y0)
        H, W = int((y1 - y0 + 2 * pad) / res), int((x1 - x0 + 2 * pad) / res)
        T2 = Affine(res, 0, x0 - pad, 0, -res, y1 + pad)
        bg = np.full((H, W), np.nan, np.float32)
        reproject(gt, bg, src_transform=gtT, src_crs=gcrs, src_nodata=np.nan, dst_transform=T2, dst_crs=(C.CRS if sens == "S2" else "EPSG:4326"),
                  dst_nodata=np.nan, resampling=Resampling.nearest)
        fig, ax = plt.subplots(figsize=(7.2, 7.2))
        ext = (x0 - pad, x1 + pad, y0 - pad, y1 + pad)
        ax.imshow(bg, extent=(ext[0], ext[1], ext[2], ext[3]), cmap="YlGn", vmin=0.1, vmax=0.8, zorder=1)
        h, w = cov.shape
        for i in range(h):
            for j in range(w):
                xa, ya, xb, yb = T.c + j * T.a, T.f + i * T.e, T.c + (j + 1) * T.a, T.f + (i + 1) * T.e
                if max(xa, xb) < ext[0] or min(xa, xb) > ext[1] or max(ya, yb) < ext[2] or min(ya, yb) > ext[3]:
                    continue
                c = cov[i, j]
                if c > 1e-9:
                    full = c >= 0.5
                    ax.add_patch(Rectangle((min(xa, xb), min(ya, yb)), abs(xb - xa), abs(yb - ya), fill=False, ec="#0b0b0b" if full else "#eb6834",
                                           lw=1.8 if full else 1.2, ls="-" if full else "--", zorder=3))
                    if sens == "S2" or abs(xb - xa) > 0:
                        ax.text((xa + xb) / 2, (ya + yb) / 2, f"{c:.2f}" if sens == "S2" else f"{c*100:.0f}", ha="center", va="center", fontsize=9 if sens == "S2" else 5.5,
                                color="#0b0b0b", zorder=4, bbox=dict(boxstyle="round,pad=0.1", fc="#fcfcfb", ec="none", alpha=0.75))
                else:
                    ax.add_patch(Rectangle((min(xa, xb), min(ya, yb)), abs(xb - xa), abs(yb - ya), fill=False, ec="#898881", lw=0.4, zorder=2))
        xs, ys = g.exterior.xy
        ax.add_patch(MPoly(np.c_[xs, ys], fill=False, ec="#2a78d6", lw=2.4, zorder=5))
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal" if sens == "S2" else 1 / np.cos(np.deg2rad(37)))
        ax.set_xticks([])
        ax.set_yticks([])
        v = L[(L.fid == fid) & (L["index"] == "ndvi") & (L.sensor == sens)].set_index("method")
        gtm = v.gt_mean.iloc[0]
        ax.set_title(f"{sens} · 필지 {fid} · {r.area_m2:,.0f} m² · 접촉 셀 {r.n_touched}, 점유율≥50% 셀 {r.n_50}\n"
                     f"NDVI  GT {gtm:.3f} | mean {v.loc['mean','value']:.3f} (오차 {r.err_mean:+.3f}) | weighted {v.loc['weighted','value']:.3f} | "
                     f"weighted_50 {v.loc['weighted_50','value']:.3f} (오차 {r.err_w50:+.3f})", fontsize=9.5, loc="left")
        ax.text(0.01, 0.01, "배경: SkySat 0.5m NDVI(GT)  ·  파란선: 필지  ·  실선 굵은 사각형: 점유율≥50% 셀  ·  주황 점선: <50% 접촉 셀  ·  숫자=점유율",
                transform=ax.transAxes, fontsize=7, color="#0b0b0b", bbox=dict(fc="#fcfcfb", ec="none", alpha=0.85), zorder=6)
        fig.tight_layout()
        fig.savefig(C.FIG / f"diag_{k}_{sens}_{fid}.png", dpi=140)
        plt.close(fig)
        print("저장", k, sens, fid)


if __name__ == "__main__":
    main()
