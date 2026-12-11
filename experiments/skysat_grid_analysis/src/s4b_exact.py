"""4b) 셀 점유율을 서브픽셀 근사 대신 '정확한 면적 교차'(shapely)로 재계산 + 그 점유율로 NDVI 추출값도 재계산.
격자(원점·셀 인덱스)는 s4 와 동일. '포함 여부(label)' 는 s4 의 기존 규칙(field_labels) 결과를 그대로 사용.
산출: output/cells_exact.csv, output/field_metrics_exact.csv  (컬럼명은 s4 산출물과 동일)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from rasterio.features import rasterize
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).parent))
import config as C

PURE, PX = 0.95, 0.5


def main():
    m0 = pd.read_csv(C.OUT / "field_metrics.csv", encoding="utf-8-sig", dtype={"fid": str})
    c0 = pd.read_csv(C.OUT / "cells.csv", dtype={"fid": str})
    lab_idx = {k: set(zip(g.row, g.col)) for k, g in c0[c0.label].groupby(["fid", "res"])}
    cells, mets = [], []
    for fid in m0.fid.unique():
        z = np.load(C.OUT / "cache" / f"{fid}.npz", allow_pickle=True)
        g = shapely.from_wkt(str(z["geom"]))
        b, rgba, nd = z["bounds"], z["rgba"], z["ndvi"]
        H, W = nd.shape
        T05 = Affine(PX, 0, b[0], 0, -PX, b[3])
        inside = rasterize([(shapely.geometry.mapping(g), 1)], (H, W), transform=T05, fill=0, dtype="uint8").astype(bool)
        valid = inside & (rgba[3] > 0) & np.isfinite(nd)
        truth = float(nd[valid].mean())
        for res in C.GRID_SIZES:
            gh, gw = int((b[3] - b[1]) / res), int((b[2] - b[0]) / res)
            x0, y1 = b[0], b[3]
            c_lo, c_hi = max(int(np.floor((g.bounds[0] - x0) / res)) - 1, 0), min(int(np.ceil((g.bounds[2] - x0) / res)) + 1, gw - 1)
            r_lo, r_hi = max(int(np.floor((y1 - g.bounds[3]) / res)) - 1, 0), min(int(np.ceil((y1 - g.bounds[1]) / res)) + 1, gh - 1)
            J, I = np.meshgrid(np.arange(c_lo, c_hi + 1), np.arange(r_lo, r_hi + 1))
            I, J = I.ravel(), J.ravel()
            bx = shapely.box(x0 + J * res, y1 - (I + 1) * res, x0 + (J + 1) * res, y1 - I * res)
            inter = shapely.area(shapely.intersection(bx, g))
            cov_f = np.zeros((gh, gw))
            cov_f[I, J] = inter / res**2
            lab_f = np.zeros((gh, gw), bool)
            for i, j in lab_idx.get((fid, res), set()):
                lab_f[i, j] = True
            k = int(res / PX)
            v = np.where(valid, nd, np.nan)[: gh * k, : gw * k].reshape(gh, k, gw, k)
            with np.errstate(all="ignore"):
                cell_nd = np.nanmean(v, axis=(1, 3))
            fin = np.isfinite(cell_nd)
            t = cov_f > 1e-6
            pure, mixed = t & (cov_f >= PURE), t & (cov_f < PURE)
            keep = t | lab_f
            rr, cc = np.nonzero(keep)
            for i, j in zip(rr, cc):
                cells.append((fid, res, int(i), int(j), float(x0 + (j + .5) * res), float(y1 - (i + .5) * res),
                              float(cov_f[i, j]), bool(lab_f[i, j]), float(cell_nd[i, j])))
            n_l = int(lab_f.sum())
            w = cov_f * (t & fin)
            w_ndvi = float((w * np.nan_to_num(cell_nd)).sum() / w.sum()) if w.sum() > 0 else np.nan
            lm, pm = lab_f & fin, pure & fin
            row = m0[(m0.fid == fid) & (m0.res == res)].iloc[0].to_dict()
            row.update(n_touched=int(t.sum()), n_label=n_l, n_pure=int(pure.sum()), n_mixed=int(mixed.sum()),
                       mixed_ratio=float(mixed.sum() / t.sum()), area_in_mixed=float(cov_f[mixed].sum() * res**2 / g.area),
                       label_area_ratio=n_l * res**2 / g.area,
                       label_outside_share=float(1 - cov_f[lab_f].sum() / n_l) if n_l else np.nan,
                       cov_area_ratio=float(cov_f.sum() * res**2 / g.area),
                       truth_ndvi=truth, w_ndvi=w_ndvi, label_ndvi=float(cell_nd[lm].mean()) if lm.any() else np.nan,
                       pure_ndvi=float(cell_nd[pm].mean()) if pm.any() else np.nan)
            mets.append(row)
    pd.DataFrame(cells, columns=["fid", "res", "row", "col", "cx", "cy", "cov", "label", "ndvi_cell"]).to_csv(C.OUT / "cells_exact.csv", index=False)
    md = pd.DataFrame(mets)
    for q in ("w", "label", "pure"):
        md[f"{q}_err"] = md[f"{q}_ndvi"] - md["truth_ndvi"]
    md.to_csv(C.OUT / "field_metrics_exact.csv", index=False, encoding="utf-8-sig")
    keep = ["n_touched", "n_label", "n_pure", "n_mixed", "mixed_ratio", "area_in_mixed", "label_area_ratio", "cov_area_ratio"]
    pd.set_option("display.width", 200)
    print("정확한 교차 (중앙값)\n", md.groupby("res")[keep].median().round(3))
    print("NDVI |오차| 중앙값\n", md.groupby("res")[["w_err", "label_err", "pure_err"]].agg(lambda x: x.abs().median()).round(4))
    print("점유율 합 면적/필지 면적 범위:", md.cov_area_ratio.min().round(4), md.cov_area_ratio.max().round(4))


if __name__ == "__main__":
    main()
