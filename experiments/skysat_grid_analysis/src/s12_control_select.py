"""12) 불일치 필지(23)와 면적·컴팩트니스가 가장 가까운 '정상' 논 2개씩(중복 없이) + 정상 밭 전부 -> data/selection_control.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import config as C

d = pd.read_csv(C.DATA / "flagged_candidates_clear1.csv", encoding="utf-8-sig", dtype={"fid": str})
f, n = d[d.dir != "정상"], d[d.dir == "정상"]
paddy = n[n.라벨_2026 == "논"].copy()
paddy["la"] = np.log(paddy.area_m2)
used, pick = set(), []
for r in f.sort_values("area_m2").itertuples():
    dist = (paddy.la - np.log(r.area_m2)).abs() + 0.5 * (paddy.compact - r.compact).abs()
    for fid in dist[~paddy.fid.isin(used)].nsmallest(2).index:
        used.add(paddy.loc[fid, "fid"]); pick.append(paddy.loc[fid].copy().rename(None))
up = n[n.라벨_2026 == "밭"].assign(stratum="정상 밭")
sel = pd.concat([pd.DataFrame(pick).assign(stratum="정상 논(크기·모양 매칭)"), up]).assign(aoi="anseong_seoun")
sel[["aoi", "capture_id", "fid", "acquired", "iou", "area_m2", "compact", "stratum"]].to_csv(C.DATA / "selection_control.csv", index=False, encoding="utf-8-sig")
print(len(sel), sel.stratum.value_counts().to_dict())
print(pd.DataFrame({"flagged": f.area_m2.describe(), "ctrl_paddy": pd.DataFrame(pick).area_m2.describe()}).round(0))
