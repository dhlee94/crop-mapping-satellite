"""일관되게 틀리는 필지('지속': 2025·2026 모두 3번 이상 틀림)가 정상 필지와 얼마나 다른가 (휴경지 가설 포함).

비교: 지속 vs 정상(wrong_ge2 에 한 번도 안 들어간 필지), 같은 라벨 클래스끼리 (논/밭, 2026 라벨 기준)
출력(OUT 기본 results_matched_v2):
  wrong_profile_ndvi.png     지역x라벨 x 영상연도 NDVI 월별 곡선 (지속: 중앙값+개별 곡선 샘플, 정상: 중앙값+사분위)
  wrong_profile_features.png 시즌 특징 분포(NDVI 최댓값, 진폭, MNDWI 최댓값) 상자그림
  wrong_profile_summary.csv  그룹별 통계 + DB 휴경/비경작 표시 비율 + 지목 분포
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

rcParams["font.family"] = "Noto Sans KR"
rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
BASE, WRONG = "#898781", "#c0392b"
MONTHS = [5, 6, 7, 8, 9, 10]
REG = {"안성 서운": "anseong_seoun", "해남 산이": "haenam_sani"}


def db_attrs(farmmap, reg):
    out = {}
    for y in (2025, 2026):
        f = next(Path(farmmap).glob(f"farmmap{y}*{reg}*.geojson"))
        feats = json.load(open(f, encoding="utf-8"))["features"]
        for ft in feats:
            p = {k.lower(): v for k, v in ft["properties"].items()}
            out.setdefault(y, {})[p["uid"]] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(PATHS.FARMMAP_OUT / "results_matched_v2"))
    ap.add_argument("--farmmap", default=str(PATHS.FARMMAP_RAW))
    a = ap.parse_args()
    inp = Path(a.inp)
    W = pd.read_csv(inp / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    g3 = pd.read_csv(inp / "wrong_ge3.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    g2 = pd.read_csv(inp / "wrong_ge2.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    persist = set(zip(g3[g3.status == "지속"].region, g3[g3.status == "지속"].field_id))
    anyw2 = set(zip(g2.region, g2.field_id))

    summ, fig1 = [], None
    fig1, axs1 = plt.subplots(4, 2, figsize=(13, 16), facecolor=SURF, sharex=True)
    fig2, axs2 = plt.subplots(2, 3, figsize=(15, 8.5), facecolor=SURF)
    row = 0
    for ri, (kr, reg) in enumerate(REG.items()):
        w = W[W.region == kr].sort_values("field_id").reset_index(drop=True)
        db = db_attrs(a.farmmap, reg)
        X = {y: pd.read_csv(inp / f"feature_matrix_{reg}_{y}.csv", dtype={"field_id": str}, encoding="utf-8-sig")
             .set_index("field_id").loc[w.field_id] for y in (2025, 2026)}
        w["grp"] = ["지속" if (kr, f) in persist else ("정상" if (kr, f) not in anyw2 else "기타")
                    for f in w.field_id]
        for li, cls in enumerate(("논", "밭")):
            ax_row = ri * 2 + li
            for ci, yr in enumerate((2025, 2026)):
                ax = axs1[ax_row, ci]
                ax.set_facecolor(SURF)
                D = X[yr][[f"ndvi_m{m}" for m in MONTHS]]
                msk = (w.label_2026 == cls).to_numpy()
                nor = D[msk & (w.grp == "정상").to_numpy()]
                per = D[msk & (w.grp == "지속").to_numpy()]
                ax.fill_between(MONTHS, nor.quantile(.25), nor.quantile(.75), color=BASE, alpha=.25, lw=0)
                ax.plot(MONTHS, nor.median(), color=BASE, lw=2.4, label=f"정상 {cls} 중앙값(띠=사분위, n={len(nor)})")
                samp = per.sample(min(40, len(per)), random_state=0)
                for _, r in samp.iterrows():
                    ax.plot(MONTHS, r.values, color=WRONG, lw=.6, alpha=.22)
                ax.plot(MONTHS, per.median(), color=WRONG, lw=2.6, label=f"지속 틀림 {cls} 중앙값 (n={len(per)}, 가는 선=40개 샘플)")
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                ax.grid(color=GRID, lw=.6)
                ax.tick_params(colors=SEC)
                ax.set_xticks(MONTHS)
                ax.set_xticklabels([f"{m}월" for m in MONTHS])
                ax.set_title(f"{kr} · 라벨 {cls} · 영상 {yr}", color=INK, fontsize=11, loc="left", fontweight="bold")
                ax.set_ylim(-.05, 1.0)
                ax.legend(frameon=False, labelcolor=SEC, fontsize=8, loc="upper left" if cls == "밭" else "lower left")
        # 시즌 특징 상자그림 (영상 2026)
        feats = [("ndvi_s_max", "NDVI 시즌 최댓값"), ("ndvi_s_range", "NDVI 진폭(최대-최소)"), ("mndwi_max_may_jul", "5~7월 MNDWI 최댓값(담수)")]
        for fi, (fc, ft) in enumerate(feats):
            ax = axs2[ri, fi]
            ax.set_facecolor(SURF)
            data, labs, cols, pos = [], [], [], 0
            ticks = []
            for cls in ("논", "밭"):
                for gname, col in (("정상", BASE), ("지속", WRONG)):
                    sel = (w.label_2026 == cls).to_numpy() & (w.grp == gname).to_numpy()
                    data.append(X[2026].loc[w.field_id[sel], fc].to_numpy()); cols.append(col); labs.append(f"{cls}\n{gname}")
                    pos += 1
            bp = ax.boxplot(data, positions=range(len(data)), widths=.6, patch_artist=True, showfliers=False)
            for patch, col in zip(bp["boxes"], cols):
                patch.set_facecolor(col); patch.set_alpha(.7); patch.set_edgecolor(INK)
            for m_ in bp["medians"]:
                m_.set_color(INK)
            ax.set_xticks(range(len(data)))
            ax.set_xticklabels(labs, color=SEC, fontsize=9)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=.6)
            ax.tick_params(colors=SEC)
            ax.set_title(f"{kr} · {ft}", color=INK, fontsize=11, loc="left", fontweight="bold")
        # 요약 통계
        for cls in ("논", "밭"):
            for gname in ("지속", "정상"):
                sel = (w.label_2026 == cls).to_numpy() & (w.grp == gname).to_numpy()
                ids = w.field_id[sel]
                p26 = [db[2026].get(i, {}) for i in ids]
                p25 = [db[2025].get(i, {}) for i in ids]
                x26 = X[2026].loc[ids]
                summ.append({"region": kr, "label_2026": cls, "group": gname, "n": int(sel.sum()),
                             "area_median_m2": float(w.loc[sel, "area_2026_m2"].median()),
                             "ndvi_max_median": float(x26["ndvi_s_max"].median()),
                             "ndvi_range_median": float(x26["ndvi_s_range"].median()),
                             "frac_ndvi_max_lt_0.5": float((x26["ndvi_s_max"] < .5).mean()),
                             "mndwi_max_may_jul_median": float(x26["mndwi_max_may_jul"].median()),
                             "db26_휴경_또는_비경작_표시": float(np.mean([bool(p.get("exept_mttr")) for p in p26])),
                             "db26_비농경_사유_표시": float(np.mean([bool(p.get("ex_mtr_non")) for p in p26])),
                             "db26_갱신_변경_신규": float(np.mean([p.get("updt_tp_nm") in ("변경", "신규") for p in p26])),
                             "지목_전": float(np.mean([p.get("ldcg_cd") == "전" for p in p26])),
                             "지목_답": float(np.mean([p.get("ldcg_cd") == "답" for p in p26])),
                             "지목_기타": float(np.mean([p.get("ldcg_cd") not in ("전", "답") for p in p26]))})
    fig1.suptitle("일관되게 틀리는 필지(빨강) vs 정상 필지(회색): 월별 NDVI", color=INK, fontsize=13, x=.01, ha="left")
    fig1.tight_layout(rect=(0, 0, 1, .97))
    fig1.savefig(inp / "wrong_profile_ndvi.png", dpi=140, facecolor=SURF)
    fig2.suptitle("시즌 특징 분포 (영상 2026): 지속 틀림 vs 정상", color=INK, fontsize=13, x=.01, ha="left")
    fig2.tight_layout(rect=(0, 0, 1, .95))
    fig2.savefig(inp / "wrong_profile_features.png", dpi=140, facecolor=SURF)
    S = pd.DataFrame(summ)
    S.to_csv(inp / "wrong_profile_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
