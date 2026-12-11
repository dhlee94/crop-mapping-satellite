"""안성 라벨이 바뀐 95개 필지(서운 11 + 추가 84)의 월별 NDVI/MNDWI/NDMI. 점선·띠 = 라벨이 안 바뀐 논/밭(중앙값, 사분위). results_anseong_all 사용."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib import rcParams
rcParams["font.family"] = "Noto Sans KR"; rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
NONG, BAT = "#1baf7a", "#eb6834"
GRP = {"밭→논 신규": "#7b3fa0", "밭→논 해소": "#c9a3e0", "논→밭 해소": "#1c5cab", "논→밭 신규": "#86b6ef"}
FM = str(PATHS.FARMMAP_OUT); R = FM + r"\results_anseong_all"; MO = [5, 6, 7, 8, 9, 10]
W = pd.read_csv(R + r"\per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig").sort_values("field_id").reset_index(drop=True)
chg = W.label_changed.to_numpy() == 1
W["dir"] = W.label_2025 + "→" + W.label_2026
d3 = pd.read_csv(R + r"\wrong_ge3.csv", dtype={"field_id": str}, encoding="utf-8-sig").set_index("field_id")
W["status"] = W.field_id.map(d3["status"]).fillna("")
W["grp"] = np.where(W.status.isin(["해소", "신규"]), W.dir + " " + W.status, "기타")
print(W[chg].grp.value_counts().to_dict())
X = {y: pd.read_csv(R + "/feature_matrix_anseong_all_" + str(y) + ".csv", dtype={"field_id": str}, encoding="utf-8-sig").set_index("field_id").loc[W.field_id] for y in (2025, 2026)}
fig, axs = plt.subplots(2, 3, figsize=(16, 8), facecolor=SURF, sharex=True)
for r, yr in enumerate((2026, 2025)):
    for c, ix in enumerate(("ndvi", "mndwi", "ndmi")):
        ax = axs[r, c]; ax.set_facecolor(SURF)
        D = X[yr][[f"{ix}_m{m}" for m in MO]]
        for cls, col in (("논", NONG), ("밭", BAT)):
            d = D[(~chg) & (W.label_2025 == cls).to_numpy()]
            ax.fill_between(MO, d.quantile(.25), d.quantile(.75), color=col, alpha=.18, lw=0)
            ax.plot(MO, d.median(), color=col, lw=1.4, ls="--", label=f"안 바뀐 {cls} 중앙값(띠=사분위)")
        for g, col in GRP.items():
            ids = W.loc[chg & (W.grp == g).to_numpy(), "field_id"]
            ax.plot(MO, D.loc[ids].median(), color=col, lw=2.6, label=f"{g} ({len(ids)})")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=.6); ax.tick_params(colors=SEC)
        ax.set_xticks(MO); ax.set_xticklabels([f"{m}월" for m in MO])
        ax.set_title(f"영상 {yr} · {ix.upper()}", color=INK, fontsize=12, loc="left")
        if r == 0 and c == 0: ax.legend(frameon=False, labelcolor=SEC, fontsize=8, loc="upper left")
fig.suptitle("안성 라벨이 바뀐 필지 95개의 월별 시계열 (보라=밭→논, 파랑=논→밭; 점선·띠=라벨이 안 바뀐 논/밭)", color=INK, fontsize=13, x=.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, .95))
fig.savefig(R + r"\anseong_changed_curves_status.png", dpi=150, facecolor=SURF)
