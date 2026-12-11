"""15) 필지 단위 집계(mean / median / 가중평균)가 해상도·포함 셀 수에 따라 얼마나 안정적인지.

- 정답(ref): SkySat 0.5m 픽셀 중 필지 내부(유효) 픽셀의 mean / median
- 격자: 3/10/20/30m, UTM 52N 60m 배수 정렬 (s4와 동일). 셀 값 = 셀 안 필지 내부 유효 픽셀 평균
- mean_label  : 추출에 포함되는 셀(기존 field_labels 규칙: <=10m 중심점, >10.5m all_touched)의 단순 평균   -> ref=mean
- median_label: 같은 셀들의 중앙값                                                                       -> ref=median
- wmean       : 필지와 겹치는 모든 셀의 면적 점유율(정확한 교차) 가중 평균 (합/가중치합)                 -> ref=mean
- 지수 7종: ndvi gndvi msavi osavi savi chl2 pri
- 주의: SkySat 클립은 필지 밖이 비어 있어 셀 값에 필지 밖 반사율이 섞이지 않는다. 즉 여기서의 오차는
        '셀 선택·가중 방식과 셀 수'에 따른 표집 오차이며, 실제 위성 혼합 픽셀의 혼입 오차는 포함하지 않는다.
산출: output_stability/long.csv, summary_*.csv, figures_stability/*.png, report_stability.md"""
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
AGG = ["mean_label", "median_label", "wmean"]
AGG_KO = {"mean_label": "mean (포함 셀 단순평균)", "median_label": "median (포함 셀 중앙값)", "wmean": "가중평균 (점유율 가중)"}
COL = {"mean_label": "#2a78d6", "median_label": "#eb6834", "wmean": "#1baf7a"}
PX, PAD = 0.5, 40.0
OUT = C.RESULTS / "output_stability"
FIG = C.RESULTS / "figures_stability"
NL = chr(10)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def md(df, f=".3f"):
    head = "| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |"
    rows = []
    for i, r in df.iterrows():
        cells = [("" if pd.isna(v) else f"{v:{f}}") if isinstance(v, (float, np.floating)) else str(v) for v in r]
        rows.append("| " + " | ".join([str(i)] + cells) + " |")
    return NL.join([head, "|" + "---|" * (len(df.columns) + 1)] + rows)


def compute():
    sel = pd.read_csv(C.SEL, encoding="utf-8-sig", dtype={"fid": str})
    feats = {}
    for _, (_, fp) in C.AOIS.items():
        for ft in json.loads(Path(fp).read_text(encoding="utf8"))["features"]:
            feats[str(ft["properties"]["ID"])] = ft
    q = sel.area_m2.quantile([1 / 3, 2 / 3]).values
    rows = []
    for r in sel.itertuples():
        ft = feats[r.fid]
        g = shape(transform_geom("EPSG:4326", CRS, ft["geometry"]))
        x0, y0, x1, y1 = g.bounds
        b = (np.floor((x0 - PAD) / 60) * 60, np.floor((y0 - PAD) / 60) * 60, np.ceil((x1 + PAD) / 60) * 60, np.ceil((y1 + PAD) / 60) * 60)
        W, H = int(round((b[2] - b[0]) / PX)), int(round((b[3] - b[1]) / PX))
        T05 = Affine(PX, 0, b[0], 0, -PX, b[3])
        inside = rasterize([(mapping(g), 1)], (H, W), transform=T05, fill=0, dtype="uint8").astype(bool)
        arr = np.full((len(IDX), H, W), np.nan, np.float32)
        for k, name in enumerate(IDX):
            with rasterio.open(C.DATA / "skysat_idx" / r.fid / f"{name}.tif") as s:
                reproject(s.read(1), arr[k], src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan,
                          dst_transform=T05, dst_crs=CRS, dst_nodata=np.nan, resampling=Resampling.nearest)
        arr[:, ~inside] = np.nan
        size_cls = "소" if r.area_m2 <= q[0] else ("중" if r.area_m2 <= q[1] else "대")
        t_mean = np.nanmean(arr, axis=(1, 2))
        t_med = np.nanmedian(arr, axis=(1, 2))
        t_sd = np.nanstd(arr, axis=(1, 2))
        n_px = np.isfinite(arr[0]).sum()
        f4326 = [{"geometry": ft["geometry"], "properties": {}}]
        for res in C.GRID_SIZES:
            gh, gw = int((b[3] - b[1]) / res), int((b[2] - b[0]) / res)
            Tg = Affine(res, 0, b[0], 0, -res, b[3])
            lab = field_labels(f4326, dict(transform=Tg, crs=CRS, height=gh, width=gw), {}) > 0
            c_lo, c_hi = max(int(np.floor((x0 - b[0]) / res)) - 1, 0), min(int(np.ceil((x1 - b[0]) / res)) + 1, gw - 1)
            r_lo, r_hi = max(int(np.floor((b[3] - y1) / res)) - 1, 0), min(int(np.ceil((b[3] - y0) / res)) + 1, gh - 1)
            J, I = np.meshgrid(np.arange(c_lo, c_hi + 1), np.arange(r_lo, r_hi + 1))
            I, J = I.ravel(), J.ravel()
            bx = shapely.box(b[0] + J * res, b[3] - (I + 1) * res, b[0] + (J + 1) * res, b[3] - I * res)
            cov = np.zeros((gh, gw))
            cov[I, J] = shapely.area(shapely.intersection(bx, g)) / res**2
            k_ = int(res / PX)
            v = arr[:, : gh * k_, : gw * k_].reshape(len(IDX), gh, k_, gw, k_)
            with np.errstate(all="ignore"):
                cell = np.nanmean(v, axis=(2, 4))
            touched = cov > 1e-6
            for ki, name in enumerate(IDX):
                cm = cell[ki]
                fin = np.isfinite(cm)
                lm, tm = lab & fin, touched & fin
                w = cov * tm
                vals = {"mean_label": (float(cm[lm].mean()) if lm.any() else np.nan, int(lm.sum())),
                        "median_label": (float(np.median(cm[lm])) if lm.any() else np.nan, int(lm.sum())),
                        "wmean": (float((w * np.nan_to_num(cm)).sum() / w.sum()) if w.sum() > 0 else np.nan, int(tm.sum()))}
                for ag, (val, n) in vals.items():
                    rows.append(dict(fid=r.fid, area_m2=r.area_m2, size=size_cls, index=name, res=res, agg=ag, value=val, n_cells=n,
                                     ref=t_med[ki] if ag == "median_label" else t_mean[ki], ref_sd_within=t_sd[ki], n_px_truth=int(n_px)))
    d = pd.DataFrame(rows)
    d["err"] = d.value - d.ref
    sig = d[d["agg"] == "mean_label"].groupby(["index", "res"]).ref.std().groupby("index").mean()  # 필지 간 표준편차(신호 크기)
    d["sig_sd"] = d["index"].map(sig)
    d["nerr"] = d.err.abs() / d.sig_sd
    return d, sig


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    d, sig = compute()
    d.to_csv(OUT / "long.csv", index=False, encoding="utf-8-sig")
    d = d.dropna(subset=["value"])

    # --- 요약: 지수 x 해상도 x 집계
    s1 = d.groupby(["index", "res", "agg"]).agg(med_abs_err=("err", lambda x: x.abs().median()), med_nerr=("nerr", "median"),
                                                p90_nerr=("nerr", lambda x: x.quantile(0.9)), bias=("err", "median"),
                                                n_cells_med=("n_cells", "median")).reset_index()
    r_ = d.groupby(["index", "res", "agg"]).apply(lambda g: np.corrcoef(g.value, g.ref)[0, 1], include_groups=False).rename("r").reset_index()
    s1 = s1.merge(r_, on=["index", "res", "agg"])
    s1.to_csv(OUT / "summary_index_res_agg.csv", index=False, encoding="utf-8-sig")

    # --- 포함 셀 수 수렴 (모든 지수 합침, 정규화 오차)
    bins = [0, 2, 5, 10, 30, 100, 1e9]
    labels = ["1–2", "3–5", "6–10", "11–30", "31–100", "101+"]
    d["nbin"] = pd.cut(d.n_cells, bins, labels=labels)
    s2 = d.groupby(["nbin", "agg"], observed=True).agg(n=("nerr", "size"), med=("nerr", "median"), p90=("nerr", lambda x: x.quantile(0.9))).reset_index()
    s2.to_csv(OUT / "summary_ncells.csv", index=False, encoding="utf-8-sig")

    # --- NDVI: 크기 등급별
    s3 = d[d["index"] == "ndvi"].groupby(["size", "res", "agg"]).err.apply(lambda x: x.abs().median()).unstack("agg")

    # --- 차트 1: 지수별 해상도-오차
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True)
    for ax, name in zip(axes.ravel(), IDX):
        for ag in AGG:
            t = s1[(s1["index"] == name) & (s1["agg"] == ag)].sort_values("res")
            ax.plot(range(len(t)), t.med_nerr, marker="o", ms=8, lw=2, color=COL[ag], label=AGG_KO[ag])
            ax.plot(range(len(t)), t.p90_nerr, ls=":", lw=1.4, color=COL[ag])
        ax.set_xticks(range(len(C.GRID_SIZES)))
        ax.set_xticklabels([f"{r}m" for r in C.GRID_SIZES])
        ax.set_title(name.upper(), loc="left", fontsize=11)
        ax.set_ylabel("오차 / 필지 간 표준편차")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e4df", lw=0.8)
    axes[1, 3].axis("off")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].legend(h, l, loc="center", frameon=False, fontsize=11, title="실선: 중앙값, 점선: 90분위")
    fig.suptitle("해상도별 필지 값의 오차 (SkySat 0.5m 정답 대비, 지수별 필지 간 표준편차로 정규화)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "error_vs_resolution.png", dpi=130)
    plt.close(fig)

    # --- 차트 2: 포함 셀 수 수렴
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (col, ttl) in zip(axes, [("med", "중앙값"), ("p90", "90분위")]):
        for ag in AGG:
            t = s2[s2["agg"] == ag].sort_values("nbin")
            ax.plot(range(len(t)), t[col], marker="o", ms=8, lw=2, color=COL[ag], label=AGG_KO[ag])
            for xi, (yv, nn) in enumerate(zip(t[col], t.n)):
                if ag == "wmean":
                    ax.text(xi, yv, f"{yv:.2f}", ha="center", va="bottom", fontsize=8, color="#0b0b0b")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_xlabel("필지당 사용 셀 수")
        ax.set_title(f"정규화 오차 {ttl} (7개 지수 합침)", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e4df", lw=0.8)
    axes[0].set_ylabel("오차 / 필지 간 표준편차")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "error_vs_ncells.png", dpi=130)
    plt.close(fig)

    # --- 리포트
    nd = s1[s1["index"] == "ndvi"]
    t_nd = nd.pivot_table(index="res", columns="agg", values=["med_abs_err", "p90_nerr"])
    t_nd.columns = [f"{'|오차| 중앙값' if a == 'med_abs_err' else '정규화 오차 P90'} · {AGG_KO[b]}" for a, b in t_nd.columns]
    t_nd.index.name = "NDVI 해상도(m)"
    t_r = s1.pivot_table(index=["index", "res"], columns="agg", values="r")
    t_r.columns = [AGG_KO[c] for c in t_r.columns]
    t_r.index.names = ["지수", "해상도(m)"]
    t_n = s1.pivot_table(index=["index", "res"], columns="agg", values="med_nerr")
    t_n.columns = [AGG_KO[c] for c in t_n.columns]
    t_n.index.names = ["지수", "해상도(m)"]
    t_s2 = s2.pivot_table(index="nbin", columns="agg", values=["med", "p90"], observed=True)
    t_s2.columns = [f"{'중앙값' if a == 'med' else 'P90'} · {AGG_KO[b]}" for a, b in t_s2.columns]
    t_s2.insert(0, "표본 수", s2.groupby("nbin", observed=True).n.sum() // 3)
    t_s2.index.name = "필지당 사용 셀 수"
    t_s3 = s3.copy()
    t_s3.columns = [AGG_KO[c] for c in t_s3.columns]
    t_s3.index.names = ["크기", "해상도(m)"]
    t_s3 = t_s3.reindex(["소", "중", "대"], level=0)
    sig_t = sig.rename("필지 간 표준편차").to_frame()
    sig_t.index.name = "지수"
    # 수렴 기준: 정규화 오차 P90 이 0.1 이하인 최소 셀 수 구간
    conv = {}
    for ag in AGG:
        t = s2[s2["agg"] == ag].sort_values("nbin")
        ok = t[t.p90 <= 0.10]
        conv[ag] = ok.nbin.iloc[0] if len(ok) else "도달 못함"
    txt = f"""# 필지 집계(mean / median / 가중평균)의 안정성: 해상도와 사용 셀 수

대상: 안성 서운 60필지, SkySat 클립(0.5m). 지수 7종(NDVI, GNDVI, MSAVI, OSAVI, SAVI, CHL2, PRI)은 SkySat DB에 계산되어 있는 값입니다.

## 정의

- **정답(ref):** SkySat 0.5m 픽셀 중 필지 내부 유효 픽셀의 mean(및 median).
- **mean (포함 셀 단순평균):** 기존 규칙으로 추출에 포함되는 셀(≤10m 중심점, 20m·30m `all_touched`) 값의 단순 평균. 정답은 픽셀 mean.
- **median (포함 셀 중앙값):** 같은 셀 값의 중앙값. 정답은 픽셀 median.
- **가중평균:** 필지와 겹치는 모든 셀의 점유율(정확한 면적 교차)로 가중한 평균(가중 합 / 가중치 합). 정답은 픽셀 mean.
- **정규화 오차:** |값 − 정답| / (60필지 간 정답의 표준편차). 지수마다 단위가 달라서 신호 크기 대비 오차로 맞췄습니다. 0.1이면 필지 간 차이의 10%만큼 틀린다는 뜻입니다.
- 셀 값은 셀 안 **필지 내부 유효 픽셀**의 평균입니다.

## 먼저 읽을 한계

1. **SkySat 클립은 필지 밖이 비어 있어서 셀 값에 필지 밖 반사율이 섞이지 않습니다.** 여기서 보는 오차는 셀 선택·가중 방식과 셀 수에 따른 표집 오차이고, 실제 위성의 혼합 픽셀(경계에서 주변 토지의 반사율이 섞이는 효과)은 포함하지 않습니다. 가중평균이 정답에 매우 가깝게 나오는 것은 이 때문이며, 실제 S2·PlanetScope 값의 안정성을 보장한다는 뜻이 아닙니다.
2. 셀 안에 클립 밖(데이터 없음) 부분이 있는 셀은 안쪽 유효 픽셀만으로 평균합니다.
3. 표본은 안성 서운 60필지(소규모·비정형 위주)이며, 한 날짜(필지별 1건)의 값입니다. 날짜가 달라지면 필지 내부 변동성이 달라져 결과가 바뀔 수 있습니다.
4. 필지 내부 변동은 작물과 시기에 따라 다르고, 이 표본은 논이 대부분입니다.
5. 3m 격자 원점은 UTM 3m 정렬 가정입니다(실제 PS 클립 격자는 필지마다 다름).

## 1. 지수별 필지 간 표준편차 (정규화 기준)

{md(sig_t, ".4f")}

## 2. NDVI: 해상도별 오차

{md(t_nd, ".4f")}

![해상도별 오차](figures_stability/error_vs_resolution.png)

## 3. 지수 7종 비교: 정규화 오차 중앙값

{md(t_n, ".3f")}

## 4. 지수 7종 비교: 정답과의 상관계수 r (60필지 간)

필지 간 순위·상대 크기가 얼마나 유지되는지입니다.

{md(t_r, ".3f")}

## 5. 사용 셀 수에 따른 수렴 (7개 지수·4개 해상도를 합침)

{md(t_s2, ".3f")}

정규화 오차 P90이 0.10 이하가 되는 최소 셀 수 구간: mean **{conv['mean_label']}**, median **{conv['median_label']}**, 가중평균 **{conv['wmean']}**.

![셀 수 수렴](figures_stability/error_vs_ncells.png)

## 6. NDVI: 필지 크기 등급별 |오차| 중앙값

{md(t_s3, ".4f")}
"""
    (C.RESULTS / "report_stability.md").write_text(txt, encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(t_nd.round(4))
    print(t_s2.round(3))
    print("수렴(P90<=0.1):", conv)
    print(t_r.loc["ndvi"].round(3))


if __name__ == "__main__":
    main()
