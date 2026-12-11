"""4번 검증 중 N번 이상 틀린 필지 추출 (리버스 5-fold, v2, 관측 수 맞춤; 시드 3회).

해당 필지 = 시드 3개 중 과반(2개 이상)에서 n_wrong >= N  (시드 변동에 흔들리지 않게)
상태: 지속(두 해 모두) / 해소(2025만) / 신규(2026만)
출력(OUT):
  wrong_ge{N}.csv     N=2,3,4  해당 필지(두 해 중 한 번이라도) 목록 + 상태 + 시드별 n_wrong + 라벨/면적
  wrong_summary.csv   지역 x N x 상태 필지 수
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MAJORITY = 2   # 3개 시드 중 이 수 이상에서 기준 충족


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(PATHS.FARMMAP_OUT / "results_matched_v2"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--thresholds", nargs="+", type=int, default=[2, 3, 4])
    a = ap.parse_args()
    inp = Path(a.inp)
    out = Path(a.out) if a.out else inp
    L = pd.read_csv(inp / "per_field_long.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    W = pd.read_csv(inp / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    base = W[["field_id", "region", "label_2025", "label_2026", "label_changed", "area_2025_m2", "area_2026_m2",
              "flight_2025_db", "flight_2026_db", "updt_tp_2026", "chg_rsn_2026"]].copy()
    pw = {}
    for y in (2025, 2026):
        p = L[L.year == y].pivot_table(index=["field_id", "region"], columns="seed", values="n_wrong").reset_index()
        p.columns = ["field_id", "region"] + [f"n_wrong_{y}_seed{s}" for s in p.columns[2:]]
        pw[y] = p
        base = base.merge(p, on=["field_id", "region"], how="left")
        sc = [c for c in base.columns if c.startswith(f"n_wrong_{y}_seed")]
        base[f"n_wrong_{y}_mean"] = base[sc].mean(axis=1)
    summ = []
    for n in a.thresholds:
        for y in (2025, 2026):
            sc = [c for c in base.columns if c.startswith(f"n_wrong_{y}_seed")]
            base[f"flag_{y}"] = ((base[sc] >= n).sum(axis=1) >= MAJORITY)
        f25, f26 = base["flag_2025"], base["flag_2026"]
        base["status"] = np.select([f25 & f26, f25 & ~f26, ~f25 & f26], ["지속", "해소", "신규"], default="")
        sel = base[base["status"] != ""].copy()
        sel.insert(2, "threshold", n)
        keep = [c for c in sel.columns if c not in ("flag_2025", "flag_2026")]
        sel = sel[keep].sort_values(["region", "status", "field_id"])
        sel.to_csv(out / f"wrong_ge{n}.csv", index=False, encoding="utf-8-sig")
        for reg, g in base.groupby("region"):
            cnt = g["status"].value_counts()
            summ.append({"region": reg, "n_wrong_ge": n, "2025_flagged": int(g.flag_2025.sum()),
                         "2026_flagged": int(g.flag_2026.sum()), "지속": int(cnt.get("지속", 0)),
                         "해소(2025만)": int(cnt.get("해소", 0)), "신규(2026만)": int(cnt.get("신규", 0)),
                         "label_changed_중": int(((g.status != "") & (g.label_changed == 1)).sum()),
                         "area_median_flagged": float(g.loc[g.status != "", "area_2026_m2"].median()),
                         "area_median_rest": float(g.loc[g.status == "", "area_2026_m2"].median())})
    pd.DataFrame(summ).to_csv(out / "wrong_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summ).round(0).to_string(index=False))


if __name__ == "__main__":
    main()
