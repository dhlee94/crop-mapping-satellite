"""8) 격자 정의별 비교 (exact 면적 교차, shapely).
 A) ps_clip : 실제 PlanetScope 클립 격자(EPSG:4326, 원점/해상도 그대로, 바깥으로 연장)
 B) utm3_0  : UTM 3m 절대좌표 정렬 격자(기존 s4 가정)
 C) shift   : 해상도 {3,10,20,30}m 격자를 (dx,dy) 4x4 지점으로 이동 -> 위치 민감도 (10m/20m의 shift=0 이 실제 S2 격자)
지표: n_pure(cov>=0.95), area_in_mixed(필지 면적 중 혼합 셀에 놓인 비율), n_label(중심점 포함 셀 수)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, shapely
from shapely.geometry import shape, box, Point
from shapely.ops import transform as shp_transform
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent))
import config as C
PURE = 0.95
to_utm = Transformer.from_crs(4326, C.UTM_EPSG, always_xy=True).transform


def cells_metrics(g, x0, y0, dx, dy, nx, ny):
    """원점(x0, y0=상단)에서 dx,dy 셀 nx*ny 격자. 반환 dict"""
    xs = x0 + dx * np.arange(nx); ys = y0 - dy * np.arange(ny)
    X, Y = np.meshgrid(xs, ys)
    boxes = shapely.box(X.ravel(), (Y - dy).ravel(), (X + dx).ravel(), Y.ravel())
    inter = shapely.area(shapely.intersection(boxes, g))
    cov = inter / (dx * dy)
    ctr = shapely.points((X + dx / 2).ravel(), (Y - dy / 2).ravel())
    lab = shapely.contains(g, ctr)
    t = cov > 1e-6
    pure, mixed = t & (cov >= PURE), t & (cov < PURE)
    return dict(n_touched=int(t.sum()), n_pure=int(pure.sum()), n_mixed=int(mixed.sum()), n_label=int(lab.sum()),
                area_in_mixed=float(inter[mixed].sum() / inter.sum()), no_pure=int(pure.sum() == 0),
                label_area_ratio=float(lab.sum() * dx * dy / g.area))


def main():
    sel = pd.read_csv(C.DATA / "selection.csv", encoding="utf-8-sig", dtype={"fid": str})
    ps = pd.read_csv(C.DATA / "grid_ref" / "ps_transforms.csv", dtype={"fid": str}).drop_duplicates("fid").set_index("fid")
    feats = {}
    for _, (_, fp) in C.AOIS.items():
        for ft in json.loads(Path(fp).read_text(encoding="utf8"))["features"]:
            feats[str(ft["properties"]["ID"])] = ft
    rows = []
    for _, r in sel.iterrows():
        g4 = shape(feats[r.fid]["geometry"])
        gu = shp_transform(to_utm, g4)
        minx, miny, maxx, maxy = gu.bounds
        if r.fid in ps.index:
            p = ps.loc[r.fid]
            res = p.res_x  # 도
            gx0, gy0, gx1, gy1 = g4.bounds
            ox = p.x0 - res * np.ceil((p.x0 - (gx0 - 0.0001)) / res)       # 같은 격자 위에서 바깥으로 연장
            oy = p.y0 + res * np.ceil(((gy1 + 0.0001) - p.y0) / res)
            nx, ny = int(np.ceil((gx1 + 0.0001 - ox) / res)) + 1, int(np.ceil((oy - (gy0 - 0.0001)) / res)) + 1
            m = cells_metrics(g4, ox, oy, res, res, nx, ny)   # 도 단위 면적비는 필지 크기에서 선형이라 정확
            ew = res * np.cos(np.deg2rad(g4.centroid.y)) * 111320; ns = res * 110950
            rows.append(dict(fid=r.fid, stratum=r.stratum, area_m2=gu.area, variant="ps_clip", res=3, shift="actual",
                             cell_ew_m=ew, cell_ns_m=ns, **m))
        for res in C.GRID_SIZES:
            offs = np.linspace(0, res, 5)[:-1] if res > 3 else np.linspace(0, res, 5)[:-1]
            for ix, ox_ in enumerate(offs):
                for iy, oy_ in enumerate(offs):
                    X0 = np.floor((minx - 40) / 60) * 60 + ox_ ; Y0 = np.ceil((maxy + 40) / 60) * 60 + oy_
                    n = int((maxx - minx + 80) / res) + 3; k = int((maxy - miny + 80) / res) + 3
                    m = cells_metrics(gu, X0, Y0, res, res, n, k)
                    rows.append(dict(fid=r.fid, stratum=r.stratum, area_m2=gu.area, variant="shift", res=res,
                                     shift=f"{ix}{iy}", cell_ew_m=res, cell_ns_m=res, **m))
    d = pd.DataFrame(rows)
    d.to_csv(C.OUT / "grid_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    a = d[d.variant == "ps_clip"]
    print("PS clip 격자: 필지", a.fid.nunique(), " 셀 크기(m) 동서/남북 중앙값", a.cell_ew_m.median().round(2), a.cell_ns_m.median().round(2))
    print(a[["n_touched", "n_pure", "n_mixed", "n_label", "area_in_mixed", "no_pure", "label_area_ratio"]].median().round(3))
    s = d[d.variant == "shift"]
    g = s.groupby(["res", "fid"]).agg(pure_min=("n_pure", "min"), pure_max=("n_pure", "max"), mix_med=("area_in_mixed", "median"),
                                       mix_min=("area_in_mixed", "min"), mix_max=("area_in_mixed", "max"), nopure=("no_pure", "mean"))
    print(g.groupby("res").agg(mix_med=("mix_med", "median"), mix_range_med=("mix_max", lambda x: (x - g.loc[x.index, "mix_min"]).median()),
                               pure_range_med=("pure_max", lambda x: (x - g.loc[x.index, "pure_min"]).median()), nopure_pct=("nopure", lambda x: x.mean() * 100)).round(3))
    z = s[s["shift"] == "00"].groupby("res")[["n_pure", "area_in_mixed", "n_label"]].median().round(3)
    print("shift=00 (정렬 격자):\n", z)


if __name__ == "__main__":
    main()
