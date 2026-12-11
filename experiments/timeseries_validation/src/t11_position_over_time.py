"""11) 시간이 지나면서 median / mean / weighted가 '가리키는 위치'가 어떻게 달라지는가 (PS 공통 3m UTM 격자, 필지 4개 case study)

t4_extract와 같은 전처리(PS 촬영별 NDVI -> 필지별 공통 3m 격자 최근접 재샘플, 셀 점유율 cov = X.cov_grid).
날짜별로
  median  : 포함 셀 값을 정렬해 가운데(t4와 같이 len//2) 셀 = 뽑힌 셀
  mean    : 하나의 셀이 아니므로 (a) 값이 mean에 가장 가까운 셀(대표 셀), (b) 유효 셀의 단순 무게중심
  weighted: (a) 값이 가중평균에 가장 가까운 셀, (b) cov 가중 무게중심
산출: output/position_over_time.csv, summary_position_over_time.csv, figures/position_over_time*.png
"""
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
sys.path.insert(0, str(ROOT.parent / "real_satellite_validation" / "src"))
import s3_extract as X  # noqa: E402
sys.path.insert(0, str(ROOT.parent / "skysat_grid_analysis" / "src"))
import config as C  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
N_PICK = {"대": 1, "중": 2, "소": 1}
MIN_OBS = 20


def ndvi(N, R):
    with np.errstate(all="ignore"):
        return (N - R) / (N + R)


def build(r, first, plan):
    g = wkt.loads(first[r.key])
    gu = shape(transform_geom("EPSG:4326", C.CRS, mapping(g)))
    folder = D / "ps" / r.key.replace(".", "p")
    P = plan[plan.key == r.key].sort_values("acq")
    x0, y0, x1, y1 = gu.bounds
    bx0, by0 = np.floor((x0 - 15) / 3) * 3, np.floor((y0 - 15) / 3) * 3
    bx1, by1 = np.ceil((x1 + 15) / 3) * 3, np.ceil((y1 + 15) / 3) * 3
    W, H = int((bx1 - bx0) / 3), int((by1 - by0) / 3)
    Tc = Affine(3, 0, bx0, 0, -3, by1)
    obs = []
    for c in P.itertuples():
        try:
            with rasterio.open(folder / f"{c.id}_sr.tif") as s:
                a = s.read().astype(float)
                T = s.transform
            with rasterio.open(folder / f"{c.id}_udm2.tif") as s:
                u = s.read(1)
        except Exception:
            continue
        v = ndvi(a[7] / 1e4, a[5] / 1e4)
        v = np.where((a[0] > 0) & (u == 1) & np.isfinite(v), v, np.nan).astype(np.float32)
        o = np.full((H, W), np.nan, np.float32)
        reproject(v, o, src_transform=T, src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=Tc, dst_crs=C.CRS, dst_nodata=np.nan, resampling=Resampling.nearest)
        obs.append((c.acq, o.ravel()))
    cov = X.cov_grid(gu, Tc, H, W).ravel()
    ii, jj = np.divmod(np.arange(H * W), W)
    cx, cy = bx0 + (jj + .5) * 3, by1 - (ii + .5) * 3
    return gu, cov, cx, cy, obs


def track(r, gu, cov, cx, cy, obs):
    rows = []
    for t, x in obs:
        v = (cov > 1e-9) & np.isfinite(x)
        if v.sum() < 3:
            continue
        idx = np.where(v)[0]
        xv, cv = x[v], cov[v]
        n = len(xv)
        mean_v, wm_v = xv.mean(), (cv * xv).sum() / cv.sum()
        pm = idx[np.argsort(xv, kind="stable")[n // 2]]
        pc_mean, pc_w = idx[np.argmin(np.abs(xv - mean_v))], idx[np.argmin(np.abs(xv - wm_v))]
        base = dict(key=r.key, size=r.size, area_m2=r.area_m2, t=t, n_valid=n)
        rows.append(dict(base, method="median", cell=int(pm), x=cx[pm], y=cy[pm], value=float(np.median(xv))))
        rows.append(dict(base, method="mean(대표셀)", cell=int(pc_mean), x=cx[pc_mean], y=cy[pc_mean], value=float(mean_v)))
        rows.append(dict(base, method="weighted(대표셀)", cell=int(pc_w), x=cx[pc_w], y=cy[pc_w], value=float(wm_v)))
        rows.append(dict(base, method="mean(무게중심)", cell=-1, x=float(cx[v].mean()), y=float(cy[v].mean()), value=float(mean_v)))
        rows.append(dict(base, method="weighted(무게중심)", cell=-1, x=float((cv * cx[v]).sum() / cv.sum()), y=float((cv * cy[v]).sum() / cv.sum()), value=float(wm_v)))
    return pd.DataFrame(rows)


def main():
    O.mkdir(exist_ok=True)
    FG.mkdir(exist_ok=True)
    caps = pd.read_csv(D / "ps_caps_meta.csv")
    first = caps.drop_duplicates("key").set_index("key").b
    F = pd.read_csv(D / "fields_204.csv", dtype={"fid": str})
    plan = pd.read_csv(D / "ps_download_plan.csv")
    plan["acq"] = pd.to_datetime(plan.acq)
    nobs = plan.groupby("key").size()
    F["nobs"] = F.key.map(nobs)
    pick = []
    for sz, k in N_PICK.items():
        g = F[(F["size"] == sz) & (F.nobs >= MIN_OBS)].copy()
        med = g.area_m2.median()
        g["dist"] = (g.area_m2 - med).abs()
        pick += list(g.sort_values("dist").iloc[:k].itertuples())
        if sz == "중" and k == 2:   # 서로 다른 크기가 되도록 하나는 중앙값에서 조금 떨어진 필지
            pass
    out, geo = [], {}
    for r in pick:
        gu, cov, cx, cy, obs = build(r, first, plan)
        t = track(r, gu, cov, cx, cy, obs)
        out.append(t)
        geo[r.key] = (gu, cov, cx, cy, obs, r)
        print(r.key, r.size, f"{r.area_m2:.0f}m2", "셀", int((cov > 1e-9).sum()), "관측", t.t.nunique(), flush=True)
    L = pd.concat(out)
    L.to_csv(O / "position_over_time.csv", index=False, encoding="utf-8-sig")

    # 요약: 연속 관측 간 위치 이동 / 셀 변경 비율 / 활동 범위
    S = []
    for (key, m), g in L.groupby(["key", "method"]):
        g = g.sort_values("t")
        step = np.hypot(np.diff(g.x), np.diff(g.y))
        S.append(dict(key=key, size=g["size"].iloc[0], area_m2=g.area_m2.iloc[0], method=m, n_obs=len(g), n_cells_med=int(g.n_valid.median()),
                      step_med_m=float(np.median(step)), step_max_m=float(step.max()),
                      cell_changed_pct=float((np.diff(g.cell) != 0).mean() * 100) if m in ("median", "mean(대표셀)", "weighted(대표셀)") else np.nan,
                      distinct_cells=int(g.cell.nunique()) if g.cell.iloc[0] >= 0 else np.nan,
                      spread_m=float(max(np.ptp(g.x), np.ptp(g.y)))))
    S = pd.DataFrame(S)
    S.to_csv(O / "summary_position_over_time.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(S.round(2).to_string())

    # ---- 그림 1: 위치 궤적
    meths = ["median", "mean(대표셀)", "weighted(대표셀)", "mean(무게중심)", "weighted(무게중심)"]
    fig, ax = plt.subplots(len(pick), len(meths), figsize=(3.6 * len(meths), 3.7 * len(pick)))
    for r_, r in enumerate(pick):
        gu, cov, cx, cy, obs, _ = geo[r.key]
        # 배경: 날짜 평균 NDVI
        V = np.stack([o[1] for o in obs], axis=1)
        bg = np.where(cov > 1e-9, np.nanmean(V, axis=1), np.nan)
        W = int(round((cx.max() - cx.min()) / 3)) + 1
        H = len(cx) // W
        for c_, m in enumerate(meths):
            a = ax[r_, c_]
            a.imshow(bg.reshape(H, W), extent=(cx.min() - 1.5, cx.max() + 1.5, cy.min() - 1.5, cy.max() + 1.5), cmap="Greys", alpha=.35, interpolation="nearest")
            gx, gy = gu.exterior.xy
            a.plot(gx, gy, color="k", lw=1)
            g = L[(L.key == r.key) & (L.method == m)].sort_values("t")
            tt = mdates.date2num(pd.to_datetime(g.t))
            a.plot(g.x, g.y, color="#888", lw=.6, zorder=2)
            sc = a.scatter(g.x, g.y, c=tt, cmap="viridis", s=30, edgecolor="w", lw=.4, zorder=3)
            a.set_aspect("equal")
            x0, y0, x1, y1 = gu.bounds
            a.set_xlim(x0 - 6, x1 + 6)
            a.set_ylim(y0 - 6, y1 + 6)
            a.set_xticks([])
            a.set_yticks([])
            s_ = S[(S.key == r.key) & (S.method == m)].iloc[0]
            a.set_title(f"{m}\n이동 중앙 {s_.step_med_m:.1f}m / 범위 {s_.spread_m:.0f}m", fontsize=9)
            if c_ == 0:
                a.set_ylabel(f"{r.size} {r.area_m2:.0f}㎡\n{s_.n_cells_med}셀", fontsize=10)
    cb = fig.colorbar(sc, ax=ax, shrink=.5, pad=.01)
    cb.ax.yaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.suptitle("날짜별로 가리키는 위치 (PS 3m 공통격자, 점 색 = 촬영일, 회색 선 = 시간순 연결)", fontsize=12)
    fig.savefig(FG / "position_over_time.png", dpi=105, bbox_inches="tight")
    plt.close(fig)

    # ---- 그림 2: 시간에 따른 x좌표 (위치 점프 확인) + 값
    fig, ax = plt.subplots(len(pick), 2, figsize=(12, 2.8 * len(pick)))
    col = {"median": "#eb6834", "mean(대표셀)": "#2a78d6", "weighted(대표셀)": "#1baf7a"}
    for r_, r in enumerate(pick):
        for m, c in col.items():
            g = L[(L.key == r.key) & (L.method == m)].sort_values("t")
            ax[r_, 0].plot(pd.to_datetime(g.t), g.x - g.x.min(), "o-", ms=3, lw=.8, color=c, label=m)
            ax[r_, 1].plot(pd.to_datetime(g.t), g.value, "o-", ms=3, lw=.8, color=c, label=m)
        ax[r_, 0].set_ylabel(f"{r.size} {r.area_m2:.0f}㎡\n선택 위치 동서 x (m)", fontsize=9)
        ax[r_, 1].set_ylabel("NDVI 값", fontsize=9)
        for a in ax[r_]:
            a.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            a.grid(alpha=.25)
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title("날짜별 선택 위치 (동서 방향)")
    ax[0, 1].set_title("날짜별 값")
    fig.tight_layout()
    fig.savefig(FG / "position_over_time_series.png", dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    main()
