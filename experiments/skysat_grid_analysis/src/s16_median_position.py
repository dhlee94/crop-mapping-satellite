"""16) median으로 필지 값을 뽑을 때, '뽑히는 셀(픽셀)의 위치'가 조건에 따라 달라지는가?  (필지 5개 case study)

s15와 같은 격자·셀 규칙(UTM 52N 60m 정렬, 셀 값 = 셀 안 필지 내부 0.5m 유효 픽셀 평균, 포함 셀 = field_labels).
포함 셀 값을 정렬해 가운데 셀을 median 셀로 본다 (n 홀수: 1개, 짝수: 가운데 2개의 평균 -> 2개 셀).
비교 축
  (a) 지수 7종      : 같은 격자에서 지수마다 median 셀이 같은가
  (b) 해상도 3/10/20/30m
  (c) 격자 이동 4종 : 격자 원점을 (0,0),(res/2,0),(0,res/2),(res/2,res/2) 이동 (3m는 0.5m 단위 3칸)
  (d) 0.5m 원픽셀 median: median 값에 가장 가까운 픽셀 위치
산출: output_median_pos/picks.csv, summary_*.csv, figures_median_pos/*.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from s2_extract_lib import field_labels

CRS = f"EPSG:{C.UTM_EPSG}"
IDX = ["ndvi", "gndvi", "msavi", "osavi", "savi", "chl2", "pri"]
FIDS = ["415503402700608", "415503303100006", "415503402900286", "415503403300339", "415503303000070"]
DESC = {"415503402700608": "대형 정형", "415503303100006": "중형", "415503402900286": "중형 정형", "415503403300339": "불규칙", "415503303000070": "소형"}
PX, PAD = 0.5, 40.0
OUT = C.RESULTS / "output_median_pos"
FIG = C.RESULTS / "figures_median_pos"
SHIFTS = {"00": (0, 0), "x": (1, 0), "y": (0, 1), "xy": (1, 1)}
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def median_picks(vals):
    """정렬 후 가운데 위치. 반환: 선택된 원소 인덱스 리스트(홀수 1, 짝수 2)."""
    o = np.argsort(vals, kind="stable")
    n = len(o)
    return [o[n // 2]] if n % 2 else [o[n // 2 - 1], o[n // 2]]


def load(fid, sel_area):
    feats = {}
    for _, (_, fp) in C.AOIS.items():
        for ft in json.loads(Path(fp).read_text(encoding="utf8"))["features"]:
            feats[str(ft["properties"]["ID"])] = ft
    ft = feats[fid]
    g = shape(transform_geom("EPSG:4326", CRS, ft["geometry"]))
    x0, y0, x1, y1 = g.bounds
    b = (np.floor((x0 - PAD) / 60) * 60, np.floor((y0 - PAD) / 60) * 60, np.ceil((x1 + PAD) / 60) * 60, np.ceil((y1 + PAD) / 60) * 60)
    W, H = int(round((b[2] - b[0]) / PX)), int(round((b[3] - b[1]) / PX))
    T05 = Affine(PX, 0, b[0], 0, -PX, b[3])
    inside = rasterize([(mapping(g), 1)], (H, W), transform=T05, fill=0, dtype="uint8").astype(bool)
    arr = np.full((len(IDX), H, W), np.nan, np.float32)
    for k, name in enumerate(IDX):
        with rasterio.open(C.DATA / "skysat_idx" / fid / f"{name}.tif") as s:
            reproject(s.read(1), arr[k], src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan,
                      dst_transform=T05, dst_crs=CRS, dst_nodata=np.nan, resampling=Resampling.nearest)
    arr[:, ~inside] = np.nan
    return ft, g, b, arr


def compute():
    sel = pd.read_csv(C.SEL, encoding="utf-8-sig", dtype={"fid": str}).set_index("fid")
    rows, maps = [], {}
    for fid in FIDS:
        ft, g, b, arr = load(fid, sel.loc[fid, "area_m2"])
        H, W = arr.shape[1:]
        f4326 = [{"geometry": ft["geometry"], "properties": {}}]
        maps[fid] = dict(g=g, b=b)
        # (d) 0.5m 원픽셀: median 값에 가장 가까운 픽셀
        for ki, name in enumerate(IDX):
            a = arr[ki]
            med = np.nanmedian(a)
            ii, jj = np.unravel_index(np.nanargmin(np.abs(a - med)), a.shape)
            rows.append(dict(fid=fid, res=0.5, shift="00", index=name, n_cells=int(np.isfinite(a).sum()), even=False,
                             px=b[0] + (jj + .5) * PX, py=b[3] - (ii + .5) * PX, picks="", value=float(med), mean_value=float(np.nanmean(a))))
        for res in C.GRID_SIZES:
            k_ = int(res / PX)
            for sh, (fx, fy) in SHIFTS.items():
                ox, oy = fx * k_ // 2, fy * k_ // 2
                X0, Y0 = b[0] + ox * PX, b[3] - oy * PX
                gh, gw = (H - oy) // k_, (W - ox) // k_
                Tg = Affine(res, 0, X0, 0, -res, Y0)
                lab = field_labels(f4326, dict(transform=Tg, crs=CRS, height=gh, width=gw), {}) > 0
                v = arr[:, oy: oy + gh * k_, ox: ox + gw * k_].reshape(len(IDX), gh, k_, gw, k_)
                with np.errstate(all="ignore"):
                    cell = np.nanmean(v, axis=(2, 4))
                for ki, name in enumerate(IDX):
                    cm = cell[ki]
                    lm = lab & np.isfinite(cm)
                    if not lm.any():
                        continue
                    ci, cj = np.where(lm)
                    vals = cm[ci, cj]
                    p = median_picks(vals)
                    pi, pj = ci[p], cj[p]
                    rows.append(dict(fid=fid, res=res, shift=sh, index=name, n_cells=int(lm.sum()), even=len(p) == 2,
                                     px=float(np.mean(X0 + (pj + .5) * res)), py=float(np.mean(Y0 - (pi + .5) * res)),
                                     picks=";".join(f"{X0 + (j + .5) * res:.1f},{Y0 - (i + .5) * res:.1f}" for i, j in zip(pi, pj)),
                                     value=float(np.mean(vals[p])), mean_value=float(vals.mean())))
                    if sh == "00" and name == "ndvi":
                        maps[fid][res] = dict(cm=cm, lm=lm, X0=X0, Y0=Y0, touched=None)
    return pd.DataFrame(rows), maps


def spread(x, y):
    """점들 사이 최대 거리(m)."""
    x, y = np.asarray(x), np.asarray(y)
    return float(np.max(np.hypot(x[:, None] - x[None], y[:, None] - y[None]))) if len(x) > 1 else 0.0


def summarize(d):
    out = []
    for (fid, res), g in d.groupby(["fid", "res"]):
        a = g[(g["shift"] == "00")]
        # (a) 지수 7종 (shift 00)
        ids = a.picks if res != 0.5 else a.px.round(1).astype(str) + "," + a.py.round(1).astype(str)
        n_distinct_idx = ids.nunique()
        sp_idx = spread(a.px, a.py)
        # (c) ndvi, 이동 4종
        b_ = g[g["index"] == "ndvi"]
        sp_sh = spread(b_.px, b_.py)
        out.append(dict(fid=fid, res=res, n_cells=int(a.n_cells.iloc[0]), even=bool(a.even.iloc[0]),
                        idx_distinct_cells=n_distinct_idx, idx_spread_m=sp_idx, ndvi_shift_spread_m=sp_sh,
                        ndvi_shift_distinct=b_.picks.nunique() if res != 0.5 else np.nan,
                        med_minus_mean_ndvi=float((b_[b_["shift"] == "00"].value - b_[b_["shift"] == "00"].mean_value).iloc[0])))
    return pd.DataFrame(out)


def figures(d, maps):
    FIG.mkdir(exist_ok=True)
    cols = [3, 10, 20, 30]
    cmap = plt.get_cmap("YlGn").copy()
    cmap.set_bad("#e9e9e9")
    for mode, ttl in (("idx", "지수 7종이 고른 median 셀 (격자 이동 없음)"), ("shift", "NDVI median 셀: 격자 이동 4종")):
        fig, ax = plt.subplots(len(FIDS), 4, figsize=(15, 3.5 * len(FIDS)))
        for r, fid in enumerate(FIDS):
            m = maps[fid]
            x0, y0, x1, y1 = m["g"].bounds
            for c, res in enumerate(cols):
                a = ax[r, c]
                mm = m[res]
                cm = np.where(mm["lm"], mm["cm"], np.nan)
                gh, gw = cm.shape
                ext = (mm["X0"], mm["X0"] + gw * res, mm["Y0"] - gh * res, mm["Y0"])
                a.imshow(np.ma.masked_invalid(cm), cmap=cmap, extent=ext, interpolation="nearest", vmin=np.nanpercentile(cm, 2), vmax=np.nanpercentile(cm, 98))
                gx, gy = m["g"].exterior.xy
                a.plot(gx, gy, color="k", lw=1)
                sub = d[(d.fid == fid) & (d.res == res)]
                if mode == "idx":
                    s0 = sub[sub["shift"] == "00"]
                    cnt = {}
                    for p in s0.picks:
                        for q in p.split(";"):
                            cnt[q] = cnt.get(q, 0) + 1
                    for q, n in cnt.items():
                        xq, yq = map(float, q.split(","))
                        a.add_patch(plt.Rectangle((xq - res / 2, yq - res / 2), res, res, fill=False, ec="#d62728", lw=2))
                        a.text(xq, yq, f"{n}/7", color="#d62728", ha="center", va="center", fontsize=9, weight="bold")
                else:
                    sh_col = {"00": "#1f77b4", "x": "#ff7f0e", "y": "#2ca02c", "xy": "#9467bd"}
                    for sh, cc in sh_col.items():
                        s = sub[(sub["index"] == "ndvi") & (sub["shift"] == sh)]
                        for q in s.picks:
                            for pq in q.split(";"):
                                xq, yq = map(float, pq.split(","))
                                a.add_patch(plt.Rectangle((xq - res / 2, yq - res / 2), res, res, fill=False, ec=cc, lw=1.6))
                                a.plot(xq, yq, "o", color=cc, ms=4)
                a.set_xlim(x0 - 6, x1 + 6)
                a.set_ylim(y0 - 6, y1 + 6)
                a.set_aspect("equal")
                a.set_xticks([])
                a.set_yticks([])
                a.set_title(f"{res}m  (셀 {int(mm['lm'].sum())}개)" if r == 0 else f"{res}m  (셀 {int(mm['lm'].sum())})", fontsize=10)
                if c == 0:
                    a.set_ylabel(f"{fid[-6:]} {DESC[fid]}\n{m['g'].area:.0f}㎡", fontsize=10)
        fig.suptitle(ttl + ("   [빨간 칸 = median으로 뽑힌 셀, 숫자 = 그 셀을 고른 지수 수]" if mode == "idx" else
                            "   [파랑=이동없음 주황=x +res/2 초록=y +res/2 보라=xy]"), fontsize=12)
        fig.tight_layout()
        fig.savefig(FIG / f"median_pos_{mode}.png", dpi=110)
        plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    d, maps = compute()
    d.to_csv(OUT / "picks.csv", index=False, encoding="utf-8-sig")
    s = summarize(d)
    s.to_csv(OUT / "summary_position.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(s.round(3).to_string())
    figures(d, maps)


if __name__ == "__main__":
    main()
