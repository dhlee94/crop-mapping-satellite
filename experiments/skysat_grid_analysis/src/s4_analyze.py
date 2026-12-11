"""4) 10m/3m(+20m/30m) 격자를 SkySat 0.5m 영상 위에 정렬하고, 기존 S2 추출 로직 적용.

- field_labels : 격자 셀 포함 여부 (<=10m: 셀 중심 기준, >10.5m: all_touched — 기존 코드 그대로)
- field_coverage: 셀 면적 중 필지 점유율 cov (0~1)  -> weighted_mean 가중치
- 격자 정렬: UTM(EPSG:32652) 절대좌표의 해상도 배수 (S2 타일 원점이 60m 배수라 10/20/30m 일치.
  PlanetScope 3m 는 같은 방식 가정 - 클립 원점은 미확인)
산출: output/cells.csv (셀 단위), output/field_metrics.csv (필지x해상도), output/cache/<fid>.npz (시각화용)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_geom
from shapely.geometry import mapping, shape

sys.path.insert(0, str(Path(__file__).parent))
import config as C
from s2_extract_lib import field_coverage, field_labels, weighted_mean

CRS = f"EPSG:{C.UTM_EPSG}"
PX = 0.5          # SkySat 기준 격자 (m)
PAD = 40.0        # 격자가 필지 밖으로 나가도록 여백 (m)
PURE = 0.95       # cov >= PURE 이면 순수 픽셀, 0<cov<PURE 이면 혼합 픽셀
NDVI_NONVEG = 0.2  # 비식생(나지/구조물) 추정 임계 (보조 지표)


def load_utm(fid, bounds):
    """SkySat 클립(RGB+alpha, NDVI)을 UTM 0.5m 격자(bounds)로 재투영."""
    minx, miny, maxx, maxy = bounds
    W, H = int(round((maxx - minx) / PX)), int(round((maxy - miny) / PX))
    T = Affine(PX, 0, minx, 0, -PX, maxy)
    d = C.DATA / "skysat" / fid
    out = {}
    with rasterio.open(d / "skysat_visual.tif") as s:
        rgba = np.zeros((4, H, W), np.uint8)
        for b in range(4):
            reproject(s.read(b + 1), rgba[b], src_transform=s.transform, src_crs=s.crs,
                      dst_transform=T, dst_crs=CRS, resampling=Resampling.nearest)
    with rasterio.open(d / "satfarm_skysat_ndvi1.tif") as s:
        nd = np.full((H, W), np.nan, np.float32)
        reproject(s.read(1), nd, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan,
                  dst_transform=T, dst_crs=CRS, dst_nodata=np.nan, resampling=Resampling.nearest)
    return T, rgba, nd


def main():
    C.OUT.mkdir(exist_ok=True)
    (C.OUT / "cache").mkdir(exist_ok=True)
    sel = pd.read_csv(C.SEL, encoding="utf-8-sig", dtype={"fid": str})
    feats = {}
    for _, (_, fp) in C.AOIS.items():
        for ft in json.loads(Path(fp).read_text(encoding="utf8"))["features"]:
            feats[str(ft["properties"]["ID"])] = ft
    cells, mets = [], []
    for _, r in sel.iterrows():
        ft = feats[r.fid]
        g_utm = shape(transform_geom("EPSG:4326", CRS, ft["geometry"]))
        area = g_utm.area
        x0, y0, x1, y1 = g_utm.bounds
        b = (np.floor((x0 - PAD) / 60) * 60, np.floor((y0 - PAD) / 60) * 60,
             np.ceil((x1 + PAD) / 60) * 60, np.ceil((y1 + PAD) / 60) * 60)  # 60m 배수 -> 모든 격자와 정렬
        T05, rgba, nd = load_utm(r.fid, b)
        H, W = nd.shape
        inside = rasterize([(mapping(g_utm), 1)], (H, W), transform=T05, fill=0, dtype="uint8").astype(bool)
        valid = inside & (rgba[3] > 0) & np.isfinite(nd)
        truth = float(nd[valid].mean()) if valid.any() else np.nan
        nonveg = float((nd[valid] < NDVI_NONVEG).mean()) if valid.any() else np.nan
        valid_frac = float(valid.sum() / max(inside.sum(), 1))
        np.savez_compressed(C.OUT / "cache" / f"{r.fid}.npz", rgba=rgba, ndvi=nd, T=np.array(tuple(T05)[:6]),
                            bounds=np.array(b), geom=g_utm.wkt)
        f4326 = [{"geometry": ft["geometry"], "properties": {}}]
        for res in C.GRID_SIZES:
            gh, gw = int((b[3] - b[1]) / res), int((b[2] - b[0]) / res)
            Tg = Affine(res, 0, b[0], 0, -res, b[3])
            prof = dict(transform=Tg, crs=CRS, height=gh, width=gw)
            lab = field_labels(f4326, prof, {}) > 0           # 포함 여부 (기존 규칙)
            covs = field_coverage(f4326, prof, {})[0]
            cov = np.zeros((gh, gw), np.float32)
            if covs:
                r0, c0, r1, c1, cv = covs
                cov[r0:r1, c0:c1] = cv
            k = int(res / PX)
            v = np.where(valid, nd, np.nan)[: gh * k, : gw * k].reshape(gh, k, gw, k)
            with np.errstate(all="ignore"):
                cell_nd = np.nanmean(v, axis=(1, 3))
            nvalid = np.isfinite(v).sum(axis=(1, 3))
            touched = cov > 0
            rr, cc = np.nonzero(touched | lab)
            for i, j in zip(rr, cc):
                cells.append((r.fid, res, int(i), int(j), float(b[0] + (j + .5) * res), float(b[3] - (i + .5) * res),
                              float(cov[i, j]), bool(lab[i, j]), int(nvalid[i, j]), float(cell_nd[i, j])))
            ok = np.isfinite(cell_nd) & touched
            w_mean, _, vfrac = weighted_mean(np.nan_to_num(cell_nd), ok, cov)
            n_t, n_l = int(touched.sum()), int(lab.sum())
            pure, mixed = touched & (cov >= PURE), touched & (cov < PURE)
            lm = lab & np.isfinite(cell_nd)
            pm = pure & np.isfinite(cell_nd)
            mets.append(dict(
                fid=r.fid, stratum=r.stratum, res=res, area_m2=area, compact=r.compact,
                n_touched=n_t, n_label=n_l, n_pure=int(pure.sum()), n_mixed=int(mixed.sum()),
                mixed_ratio=mixed.sum() / n_t if n_t else np.nan,
                area_in_mixed=float(cov[mixed].sum() * res**2 / area),     # 필지 면적 중 혼합 셀에 있는 비율
                label_area_ratio=n_l * res**2 / area,                        # 포함 셀 면적 / 필지 면적
                label_outside_share=float(1 - cov[lab].sum() / n_l) if n_l else np.nan,  # 포함 셀 면적 중 필지 밖 비율
                cov_area_ratio=float(cov.sum() * res**2 / area),
                truth_ndvi=truth, w_ndvi=w_mean, label_ndvi=float(cell_nd[lm].mean()) if lm.any() else np.nan,
                pure_ndvi=float(cell_nd[pm].mean()) if pm.any() else np.nan,
                valid_frac_sky=valid_frac, nonveg_share=nonveg))
    cd = pd.DataFrame(cells, columns=["fid", "res", "row", "col", "cx", "cy", "cov", "label", "n_valid_px", "ndvi_cell"])
    md = pd.DataFrame(mets)
    for m in ("w", "label", "pure"):
        md[f"{m}_err"] = md[f"{m}_ndvi"] - md["truth_ndvi"]
    cd.to_csv(C.OUT / "cells.csv", index=False)
    md.to_csv(C.OUT / "field_metrics.csv", index=False, encoding="utf-8-sig")
    print(md.groupby("res")[["n_touched", "n_label", "n_pure", "n_mixed", "mixed_ratio", "area_in_mixed",
                             "label_area_ratio", "label_outside_share", "w_err", "label_err", "pure_err"]].median().round(3))


if __name__ == "__main__":
    main()
