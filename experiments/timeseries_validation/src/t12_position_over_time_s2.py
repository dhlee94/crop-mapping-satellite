"""12) t11과 같은 분석을 Sentinel-2 10m 격자로. 필지는 t11이 쓴 4개(output/position_over_time.csv의 key).
t4와 같은 규칙: 필지 접촉 셀에 구름/그림자/NoData가 하나라도 있는 날짜는 제외 -> 날짜마다 유효 셀 집합이 같다.
산출: output/position_over_time_s2.csv, summary_position_over_time_s2.csv, figures/position_over_time_s2*.png"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_geom
from shapely import wkt
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[1]
D, O, FG = ROOT / "data", PATHS.exp_results("timeseries_validation") / "output", PATHS.exp_results("timeseries_validation") / "figures"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT.parent / "real_satellite_validation" / "src"))
import s3_extract as X  # noqa: E402
sys.path.insert(0, str(ROOT.parent / "skysat_grid_analysis" / "src"))
import config as C  # noqa: E402
from t11_position_over_time import ndvi, track  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def main():
    keys = list(pd.read_csv(O / "position_over_time.csv").drop_duplicates("key").itertuples())
    caps = pd.read_csv(D / "ps_caps_meta.csv")
    first = caps.drop_duplicates("key").set_index("key").b
    sc = pd.read_csv(D / "s2_scenes.csv")
    sc["date"] = pd.to_datetime(sc.date)
    arrs = {}
    for s_ in sc.itertuples():
        a = {}
        for b in ("B04", "B08"):
            with rasterio.open(D / "s2" / s_.scene / f"{b}.tif") as s:
                a[b] = s.read(1)
                if b == "B04":
                    T = s.transform
        arrs[s_.scene] = (a, T)
    out, geo = [], {}
    for r in keys:
        g = shape(transform_geom("EPSG:4326", C.CRS, mapping(wkt.loads(first[r.key]))))
        x0, y0, x1, y1 = g.bounds
        per, ref = {}, None
        for s_ in sc.itertuples():
            a, T = arrs[s_.scene]
            c0 = int((x0 - T.c) // T.a) - 2
            c1 = int((x1 - T.c) // T.a) + 3
            r0 = int((T.f - y1) // -T.e) - 2
            r1 = int((T.f - y0) // -T.e) + 3
            H, W = a["B04"].shape
            if c0 < 0 or r0 < 0 or c1 > W or r1 > H:
                continue
            sub = lambda b: a[b][r0:r1, c0:c1]  # noqa: E731
            Ts = T * Affine.translation(c0, r0)
            off = 1000 if float(s_.baseline) >= 4 else 0
            red, nir = (sub("B04").astype(float) - off) / 1e4, (sub("B08").astype(float) - off) / 1e4
            nodata = (sub("B04") == 0) | (sub("B08") == 0)
            scl = np.zeros(red.shape, np.uint8)
            with rasterio.open(D / "s2" / s_.scene / "SCL.tif") as sr:
                reproject(sr.read(1), scl, src_transform=sr.transform, src_crs=sr.crs, dst_transform=Ts, dst_crs=sr.crs, resampling=Resampling.nearest)
            valid = ~nodata & ~np.isin(scl, C.SCL_BAD)
            cov = X.cov_grid(g, Ts, *red.shape)
            touched = cov > 1e-9
            if touched.sum() == 0 or nodata[touched].any() or (~valid[touched]).any():
                continue
            if ref is None:
                ref = (Ts, red.shape, cov.ravel())
            per[s_.date] = np.where(valid, ndvi(nir, red), np.nan).ravel()
        if len(per) < 3:
            print(r.key, "S2 날짜 부족", len(per))
            continue
        Ts, (H, W), cov = ref
        ii, jj = np.divmod(np.arange(H * W), W)
        cx, cy = Ts.c + (jj + .5) * 10, Ts.f - (ii + .5) * 10
        obs = sorted(per.items())
        rr = type("R", (), dict(key=r.key, size=r.size, area_m2=r.area_m2))
        t = track(rr, g, cov, cx, cy, obs)
        out.append(t)
        geo[r.key] = (g, cov, cx, cy, obs, rr, (H, W))
        print(r.key, r.size, f"{r.area_m2:.0f}m2", "셀", int((cov > 1e-9).sum()), "날짜", t.t.nunique(), flush=True)
    L = pd.concat(out)
    L.to_csv(O / "position_over_time_s2.csv", index=False, encoding="utf-8-sig")

    S = []
    for (key, m), g in L.groupby(["key", "method"]):
        g = g.sort_values("t")
        step = np.hypot(np.diff(g.x), np.diff(g.y))
        S.append(dict(key=key, size=g["size"].iloc[0], area_m2=g.area_m2.iloc[0], method=m, n_obs=len(g), n_cells=int(g.n_valid.median()),
                      step_med_m=float(np.median(step)), step_max_m=float(step.max()),
                      cell_changed_pct=float((np.diff(g.cell) != 0).mean() * 100) if g.cell.iloc[0] >= 0 else np.nan,
                      distinct_cells=int(g.cell.nunique()) if g.cell.iloc[0] >= 0 else np.nan,
                      spread_m=float(max(np.ptp(g.x), np.ptp(g.y)))))
    S = pd.DataFrame(S)
    S.to_csv(O / "summary_position_over_time_s2.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(S.round(2).to_string())

    meths = ["median", "mean(대표셀)", "weighted(대표셀)", "mean(무게중심)", "weighted(무게중심)"]
    ks = list(geo)
    fig, ax = plt.subplots(len(ks), len(meths), figsize=(3.6 * len(meths), 3.7 * len(ks)), squeeze=False)
    for r_, k in enumerate(ks):
        g, cov, cx, cy, obs, rr, (H, W) = geo[k]
        for c_, m in enumerate(meths):
            a = ax[r_, c_]
            a.imshow(np.where(cov > 1e-9, cov, np.nan).reshape(H, W), extent=(cx.min() - 5, cx.max() + 5, cy.min() - 5, cy.max() + 5), cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest")
            gx, gy = g.exterior.xy
            a.plot(gx, gy, color="k", lw=1)
            d = L[(L.key == k) & (L.method == m)].sort_values("t")
            tt = mdates.date2num(pd.to_datetime(d.t))
            a.plot(d.x, d.y, color="#888", lw=.6, zorder=2)
            sc_ = a.scatter(d.x, d.y, c=tt, cmap="viridis", s=36, edgecolor="w", lw=.4, zorder=3, vmin=mdates.date2num(pd.Timestamp("2026-04-01")), vmax=mdates.date2num(pd.Timestamp("2026-10-31")))
            a.set_aspect("equal")
            bx0, by0, bx1, by1 = g.bounds
            a.set_xlim(bx0 - 12, bx1 + 12)
            a.set_ylim(by0 - 12, by1 + 12)
            a.set_xticks([])
            a.set_yticks([])
            s_ = S[(S.key == k) & (S.method == m)].iloc[0]
            a.set_title(f"{m}\n이동 중앙 {s_.step_med_m:.1f}m / 범위 {s_.spread_m:.0f}m", fontsize=9)
            if c_ == 0:
                a.set_ylabel(f"{rr.size} {rr.area_m2:.0f}㎡\n{s_.n_cells}셀, {s_.n_obs}일", fontsize=10)
    cb = fig.colorbar(sc_, ax=ax, shrink=.5, pad=.01)
    cb.ax.yaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.suptitle("S2 10m: 날짜별로 가리키는 위치 (점 색 = 관측일, 배경 = 셀 점유율)", fontsize=12)
    FG.mkdir(exist_ok=True)
    fig.savefig(FG / "position_over_time_s2.png", dpi=105, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(len(ks), 2, figsize=(12, 2.8 * len(ks)), squeeze=False)
    col = {"median": "#eb6834", "mean(대표셀)": "#2a78d6", "weighted(대표셀)": "#1baf7a"}
    for r_, k in enumerate(ks):
        rr = geo[k][5]
        for m, c in col.items():
            d = L[(L.key == k) & (L.method == m)].sort_values("t")
            ax[r_, 0].plot(pd.to_datetime(d.t), d.x - d.x.min(), "o-", ms=3, lw=.8, color=c, label=m)
            ax[r_, 1].plot(pd.to_datetime(d.t), d.value, "o-", ms=3, lw=.8, color=c, label=m)
        ax[r_, 0].set_ylabel(f"{rr.size} {rr.area_m2:.0f}㎡\n선택 위치 동서 x (m)", fontsize=9)
        ax[r_, 1].set_ylabel("NDVI 값", fontsize=9)
        for a in ax[r_]:
            a.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            a.grid(alpha=.25)
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title("S2: 날짜별 선택 위치 (동서 방향)")
    ax[0, 1].set_title("날짜별 값")
    fig.tight_layout()
    fig.savefig(FG / "position_over_time_s2_series.png", dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    main()
