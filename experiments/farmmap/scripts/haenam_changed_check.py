"""해남에서 논/밭 라벨이 바뀐 필지의 시계열이 어느 클래스에 가까운지 본다.

외부 판정자: 라벨이 바뀌지 않은 필지(6,489개)만으로 학습한 분류기(RF, LogReg)를 같은 영상 연도의 특징에 적용.
  -> 바뀐 필지는 학습에 들어가지 않으므로 그 필지의 라벨(2025/2026)과 무관한 판정.
그룹(방향 x 상태): wrong_ge3.csv 의 status(해소/신규/지속) 사용 (3번 이상 틀림, 시드 과반)
출력(OUT 기본 results_matched_v2):
  haenam_changed_judge.csv  바뀐 필지별 P(논) (영상 2025/2026 x 모델 RF/LogReg), 그룹
  haenam_changed_curves.png 월별 NDVI / MNDWI / NDMI: 그룹 중앙값 vs 안 바뀐 논/밭 IQR 띠
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rcParams["font.family"] = "Noto Sans KR"
rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
NONG, BAT = "#1baf7a", "#eb6834"
MONTHS = [5, 6, 7, 8, 9, 10]
GRP_COL = {"밭→논 신규": "#7b3fa0", "밭→논 해소": "#c9a3e0", "논→밭 해소": "#1c5cab", "논→밭 신규": "#86b6ef"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(PATHS.FARMMAP_OUT / "results_matched_v2"))
    a = ap.parse_args()
    inp = Path(a.inp)
    W = pd.read_csv(inp / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    W = W[W.region == "해남 산이"].sort_values("field_id").reset_index(drop=True)
    d3 = pd.read_csv(inp / "wrong_ge3.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    d3 = d3[d3.region == "해남 산이"].set_index("field_id")
    chg = W["label_changed"].to_numpy() == 1
    X = {y: pd.read_csv(inp / f"feature_matrix_haenam_sani_{y}.csv", dtype={"field_id": str},
                        encoding="utf-8-sig").set_index("field_id").loc[W["field_id"]] for y in (2025, 2026)}

    res = W.loc[chg, ["field_id", "label_2025", "label_2026", "area_2026_m2"]].copy()
    res["status"] = res["field_id"].map(d3["status"]).fillna("")
    res["direction"] = res["label_2025"] + "→" + res["label_2026"]
    res["group"] = np.where(res["status"].isin(["해소", "신규"]), res["direction"] + " " + res["status"], "기타")
    y_ref = W.loc[~chg, "label_2025"].to_numpy()          # 안 바뀐 필지: 두 해 라벨 동일
    for yr in (2025, 2026):
        Xtr, Xte = X[yr].to_numpy(float)[~chg], X[yr].to_numpy(float)[chg]
        for nm, mdl in (("rf", RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=0)),
                        ("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")))):
            mdl.fit(Xtr, y_ref)
            res[f"p_nong_img{yr}_{nm}"] = mdl.predict_proba(Xte)[:, list(mdl.classes_).index("논")]
    res.to_csv(inp / "haenam_changed_judge.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    print("그룹별: 필지 수, 외부 판정자가 '논'으로 본 비율 (P(논)>=0.5)")
    rows = []
    for g, d in res.groupby("group"):
        r = {"group": g, "n": len(d)}
        for yr in (2025, 2026):
            for nm in ("rf", "logreg"):
                r[f"논으로 판정 img{yr} {nm}"] = (d[f"p_nong_img{yr}_{nm}"] >= .5).mean()
        r["P(논) 평균 img2026 rf"] = d["p_nong_img2026_rf"].mean()
        r["P(논) 평균 img2025 rf"] = d["p_nong_img2025_rf"].mean()
        r["면적 중앙값 m2"] = d["area_2026_m2"].median()
        rows.append(r)
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))
    # 2026 라벨과의 일치율(외부 판정 = 2026 라벨) / 2025 라벨과의 일치율
    print("\n외부 판정(RF, 같은 해 영상)이 라벨과 일치하는 비율")
    for g, d in res.groupby("group"):
        for yr in (2025, 2026):
            pred = np.where(d[f"p_nong_img{yr}_rf"] >= .5, "논", "밭")
            print(f"  {g:10s} n={len(d):3d} 영상{yr}: 2025라벨과 {np.mean(pred == d.label_2025):.2f}  2026라벨과 {np.mean(pred == d.label_2026):.2f}")

    # 그림: 월별 NDVI/MNDWI/NDMI
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), facecolor=SURF, sharex=True)
    for r_i, yr in enumerate((2026, 2025)):
        for c_i, ix in enumerate(("ndvi", "mndwi", "ndmi")):
            ax = axs[r_i, c_i]
            ax.set_facecolor(SURF)
            cols = [f"{ix}_m{m}" for m in MONTHS]
            if ix == "ndvi":
                cols = [f"ndvi_m{m}" for m in MONTHS]
            D = X[yr][cols]
            for cls, col in (("논", NONG), ("밭", BAT)):
                dd = D[(~chg) & (W["label_2025"] == cls).to_numpy()]
                ax.fill_between(MONTHS, dd.quantile(.25), dd.quantile(.75), color=col, alpha=.18, lw=0)
                ax.plot(MONTHS, dd.median(), color=col, lw=1.4, ls="--", alpha=.9, label=f"안 바뀐 {cls} 중앙값(띠=사분위)")
            for g, col in GRP_COL.items():
                ids = res.loc[res.group == g, "field_id"]
                if len(ids):
                    ax.plot(MONTHS, D.loc[ids].median(), color=col, lw=2.6, label=f"{g} ({len(ids)})")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color=GRID, lw=.6)
            ax.tick_params(colors=SEC)
            ax.set_xticks(MONTHS)
            ax.set_xticklabels([f"{m}월" for m in MONTHS])
            ax.set_title(f"영상 {yr} · {ix.upper()}", color=INK, fontsize=12, loc="left", fontweight="bold")
            if r_i == 0 and c_i == 0:
                ax.legend(frameon=False, labelcolor=SEC, fontsize=8, loc="upper left")
    fig.suptitle("해남 라벨이 바뀐 필지의 월별 시계열 (보라=밭→논, 파랑=논→밭; 점선·띠=라벨이 안 바뀐 논/밭)",
                 color=INK, fontsize=13, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(inp / "haenam_changed_curves.png", dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main()
