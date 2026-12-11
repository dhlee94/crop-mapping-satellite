"""안성 서운(5,466) + 안성 변경 필지(84) 를 합쳐 matched_kfold_v2 (리버스 5-fold) 실행. 결과: outputs/farmmap/results_anseong_all"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, shutil
from pathlib import Path
import pandas as pd
FM = PATHS.FARMMAP_OUT; W = PATHS.FARMMAP_WORK; WA = PATHS.FARMMAP_WORK_ALL
(WA / "stats").mkdir(parents=True, exist_ok=True)
for y in (2025, 2026):
    name = f"aoi_anseong_all_{y}"; od = WA / "stats" / name; od.mkdir(exist_ok=True)
    for res in ("10m", "20m"):
        parts = [pd.read_csv(W / "stats" / f"aoi_{r}_{y}" / f"aoi_{r}_{y}_stats_{res}.csv", dtype={"field_id": str}, encoding="utf-8-sig")
                 for r in ("anseong_seoun", "anseong_chg")]
        pd.concat(parts).to_csv(od / f"{name}_stats_{res}.csv", index=False, encoding="utf-8-sig")
m = pd.read_csv(W / "farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")
m = m[m.region == "안성 서운"].copy(); m["group"] = "서운"
c = pd.read_csv(W / "anseong_chg_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")
c["label_changed"] = (c.label_2025 != c.label_2026).astype(int); c["group"] = "변경추가"
a = pd.concat([m, c], ignore_index=True); a["region"] = "안성 전체"
a.to_csv(WA / "farmmap_fields_meta.csv", index=False, encoding="utf-8-sig")
print(len(a), a.groupby("group").label_changed.agg(["size", "sum"]).to_dict())
import matched_kfold_v2 as mk
mk.REGIONS.clear(); mk.REGIONS["anseong_all"] = "안성 전체"
sys.argv = ["x", "--work", str(WA), "--out", str(FM / "results_anseong_all")]
mk.main()
