"""3) 실제 S2(10m) / PlanetScope(3m, 클립 격자) 영상에서 4가지 추출 기법 적용 + SkySat 0.5m GT 산출.

지수(5종): ndvi gndvi msavi osavi savi  - 센서별 반사율 밴드에서 픽셀 단위로 계산(B,G,R,NIR 공통)
  NDVI=(N-R)/(N+R)  GNDVI=(N-G)/(N+G)  SAVI=1.5(N-R)/(N+R+0.5)  OSAVI=(N-R)/(N+R+0.16)
  MSAVI=(2N+1-sqrt((2N+1)^2-8(N-R)))/2        (※ SkySat의 계산식은 확인하지 못해 표준식 가정)
격자: S2 = 윈도 네이티브 UTM 10m 격자, PS = 클립의 EPSG:4326 격자(약 2.8x3.4m, 위성 원본 3m 격자가 아님)
셀 집합: all_touched = 폴리곤과 면적이 겹치는(cov>0) 셀 중 값이 있는(valid) 셀
  mean / median / weighted(점유율 가중평균, 합/가중치합) / weighted_50(cov>=0.5 셀만 가중평균)
  fallback: weighted_50_maxcell(없으면 최대 점유율 셀), weighted_50_wfb(없으면 weighted)
GT: SkySat 0.5m 지수 중 필지 내부 유효 픽셀의 mean / median
산출: output/extract_long.csv, output/cells/<sensor>_<fid>.npz (진단 그림용)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_geom
from shapely.geometry import mapping, shape

sys.path.insert(0, str(Path(__file__).parent))
import config as C

IDX = C.INDICES
METHODS = ["mean", "median", "weighted", "weighted_50", "weighted_50_maxcell", "weighted_50_wfb"]


def indices(B, G, R, N):
    with np.errstate(all="ignore"):
        out = {"ndvi": (N - R) / (N + R), "gndvi": (N - G) / (N + G), "savi": 1.5 * (N - R) / (N + R + 0.5),
               "osavi": (N - R) / (N + R + 0.16)}
        out["msavi"] = (2 * N + 1 - np.sqrt(np.maximum((2 * N + 1) ** 2 - 8 * (N - R), 0))) / 2
    return out


def cov_grid(g, T, h, w):
    """셀 점유율(정확한 면적 교차). T: 격자 transform (a,e 부호 무관), g: 같은 좌표계 폴리곤"""
    J, I = np.meshgrid(np.arange(w), np.arange(h))
    I, J = I.ravel(), J.ravel()
    xs0, ys0 = T.c + J * T.a, T.f + I * T.e
    xs1, ys1 = T.c + (J + 1) * T.a, T.f + (I + 1) * T.e
    boxes = shapely.box(np.minimum(xs0, xs1), np.minimum(ys0, ys1), np.maximum(xs0, xs1), np.maximum(ys0, ys1))
    near = shapely.intersects(boxes, g)
    cov = np.zeros(h * w)
    if near.any():
        inter = shapely.area(shapely.intersection(boxes[near], g))
        cov[near] = inter / shapely.area(boxes[near])
    return cov.reshape(h, w)


def aggregate(cov, valid, vals):
    t = cov > 1e-9
    v = t & valid & np.isfinite(vals)
    n_t, n_v = int(t.sum()), int(v.sum())
    res = {"n_touched": n_t, "n_valid": n_v, "area_valid_frac": float(cov[v].sum() / cov[t].sum()) if t.any() else np.nan}
    if n_v == 0:
        return {m: np.nan for m in METHODS} | res | {"n_50": 0}
    x, c = vals[v], cov[v]
    m50 = c >= 0.5
    w50 = float((c[m50] * x[m50]).sum() / c[m50].sum()) if m50.any() else np.nan
    wall = float((c * x).sum() / c.sum())
    return {"mean": float(x.mean()), "median": float(np.median(x)), "weighted": wall, "weighted_50": w50,
            "weighted_50_maxcell": w50 if m50.any() else float(x[np.argmax(c)]),
            "weighted_50_wfb": w50 if m50.any() else wall} | res | {"n_50": int(m50.sum())}


def gt_values(fid, g_utm):
    x0, y0, x1, y1 = g_utm.bounds
    b = (np.floor((x0 - 20) / 60) * 60, np.floor((y0 - 20) / 60) * 60, np.ceil((x1 + 20) / 60) * 60, np.ceil((y1 + 20) / 60) * 60)
    W, H = int(round((b[2] - b[0]) / 0.5)), int(round((b[3] - b[1]) / 0.5))
    T = Affine(0.5, 0, b[0], 0, -0.5, b[3])
    inside = rasterize([(mapping(g_utm), 1)], (H, W), transform=T, fill=0, dtype="uint8").astype(bool)
    out = {}
    for name in IDX:
        a = np.full((H, W), np.nan, np.float32)
        with rasterio.open(C.GT_DIR / fid / f"{name}.tif") as s:
            reproject(s.read(1), a, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=T, dst_crs=C.CRS,
                      dst_nodata=np.nan, resampling=Resampling.nearest)
        v = a[inside & np.isfinite(a)]
        out[name] = (float(v.mean()), float(np.median(v)), int(v.size), float(v.size / inside.sum()))
    return out


def s2_cells(fid, g_utm):
    d = C.DATA / "s2" / fid
    with rasterio.open(d / "B04.tif") as s:
        T, shp, tags = s.transform, s.shape, s.tags()
    arr = {}
    for b in ("B02", "B03", "B04", "B08"):
        with rasterio.open(d / f"{b}.tif") as s:
            arr[b] = s.read(1).astype(np.float64)
    off = -1000.0 if float(tags.get("baseline", "5")) >= 4.0 else 0.0
    nodata = np.zeros(shp, bool)
    for b in arr:
        nodata |= arr[b] <= 0
    refl = {b: (arr[b] + off) / 10000.0 for b in arr}
    scl = np.zeros(shp, np.uint8)
    with rasterio.open(d / "SCL.tif") as s:
        reproject(s.read(1), scl, src_transform=s.transform, src_crs=s.crs, dst_transform=T, dst_crs=s.crs, resampling=Resampling.nearest)
    valid = ~nodata & ~np.isin(scl, C.SCL_BAD)
    ind = indices(refl["B02"], refl["B03"], refl["B04"], refl["B08"])
    cov = cov_grid(g_utm, T, *shp)
    return T, cov, valid, ind


def ps_cells(fid, g4326):
    d = C.DATA / "ps" / fid
    with rasterio.open(d / "sr.tif") as s:
        a = s.read().astype(np.float64)
        T = s.transform
    with rasterio.open(d / "udm2.tif") as s:
        u = s.read()
    refl = a / 10000.0                                  # 8밴드: 1 coastal 2 blue 3 greenI 4 green 5 yellow 6 red 7 rededge 8 NIR
    valid = (a[0] > 0) & (u[0] == 1)                    # udm2 band1 = clear
    ind = indices(refl[1], refl[3], refl[5], refl[7])
    cov = cov_grid(g4326, T, a.shape[1], a.shape[2])
    return T, cov, valid, ind


def main():
    C.OUT.mkdir(exist_ok=True)
    (C.OUT / "cells").mkdir(exist_ok=True)
    sel = pd.read_csv(C.SELECTION, encoding="utf-8-sig", dtype={"fid": str}).set_index("fid")
    feats = {str(f["properties"]["ID"]): f for f in json.loads(C.FIELDS_GEOJSON.read_text(encoding="utf8"))["features"]}
    s2m = set(pd.read_csv(C.DATA / "s2_match.csv", encoding="utf-8-sig", dtype={"fid": str}).fid)
    psm = set(pd.read_csv(C.DATA / "ps_match.csv", encoding="utf-8-sig", dtype={"fid": str}).fid)
    rows = []
    for fid in sorted(s2m | psm):
        g4326 = shape(feats[fid]["geometry"])
        g_utm = shape(transform_geom("EPSG:4326", C.CRS, feats[fid]["geometry"]))
        gt = gt_values(fid, g_utm)
        for sensor, have, fn, g in (("S2", s2m, s2_cells, g_utm), ("PS", psm, ps_cells, g4326)):
            if fid not in have:
                continue
            T, cov, valid, ind = fn(fid, g)
            np.savez_compressed(C.OUT / "cells" / f"{sensor}_{fid}.npz", T=np.array(tuple(T)[:6]), cov=cov, valid=valid,
                                **{k: v.astype(np.float32) for k, v in ind.items()})
            for name in IDX:
                r = aggregate(cov, valid, ind[name])
                for m in METHODS:
                    rows.append(dict(sensor=sensor, fid=fid, index=name, method=m, value=r[m],
                                     gt_mean=gt[name][0], gt_median=gt[name][1], gt_px=gt[name][2], gt_valid_frac=gt[name][3],
                                     area_m2=float(sel.loc[fid, "area_m2"]), n_touched=r["n_touched"], n_valid=r["n_valid"], n_50=r["n_50"],
                                     area_valid_frac=r["area_valid_frac"]))
    d = pd.DataFrame(rows)
    d["gt"] = np.where(d.method == "median", d.gt_median, d.gt_mean)
    d.to_csv(C.OUT / "extract_long.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(d.groupby(["sensor", "method"]).agg(필지=("fid", "nunique"), 값있음=("value", lambda x: x.notna().mean())).round(3))
    nd = d[(d["index"] == "ndvi") & (d.method == "mean")]
    print(nd.groupby("sensor")[["n_touched", "n_valid", "n_50", "area_valid_frac", "gt_valid_frac"]].median().round(2))
    print("NDVI 값 범위(센서별 mean):", nd.groupby("sensor").value.agg(["min", "max"]).round(2).to_dict(), "GT:", nd["gt"].agg(["min", "max"]).round(2).to_dict())


if __name__ == "__main__":
    main()
