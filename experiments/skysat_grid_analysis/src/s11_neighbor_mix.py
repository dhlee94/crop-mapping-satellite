"""11) 주변 경작지 영향(면적 기준): 필지가 걸친 격자 셀의 면적이 무엇으로 채워지는가?
각 셀 면적 = 대상 필지 + 이웃 필지(FarmMap 2026 분류별) + 미분류(FarmMap 폴리곤 밖: 농로·수로·도로 등).
셀 집합: label(기존 규칙으로 추출에 포함되는 셀) / touched(필지와 조금이라도 겹치는 셀).
SKY_SET 환경변수로 세트 선택(기본 60필지 / flagged 23필지). 산출: output*/neighbor_mix.csv
주의: SkySat 클립에 필지 밖 영상이 없으므로 분광 영향이 아니라 '면적 구성'이다."""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).parent))
import config as C

CLS = ["밭", "논", "시설", "과수", "인삼", "비경지"]


def main():
    nb = gpd.read_file(C.AOIS["anseong_seoun"][1]).to_crs(C.UTM_EPSG)
    nb["ID"] = nb["ID"].astype(str)
    nb = nb[["ID", "CLSF_NM", "geometry"]].reset_index(drop=True)
    cls_of = dict(zip(nb.ID, nb.CLSF_NM))
    geoms, ids, cn = nb.geometry.values, nb.ID.values, nb.CLSF_NM.values
    tree = shapely.STRtree(geoms)
    cells = pd.read_csv(C.OUT / "cells_exact.csv", dtype={"fid": str})
    rows = []
    for (fid, res), d in cells.groupby(["fid", "res"]):
        own = cls_of.get(fid, "?")
        for cset, dd in (("label", d[d.label]), ("touched", d[d["cov"] > 1e-6])):
            if dd.empty:
                continue
            boxes = shapely.box(dd.cx.values - res / 2, dd.cy.values - res / 2, dd.cx.values + res / 2, dd.cy.values + res / 2)
            acc = {c: 0.0 for c in CLS}
            acc["기타"] = 0.0
            same = 0.0
            for b in boxes:
                for k in tree.query(b):
                    if ids[k] == fid:
                        continue
                    a = shapely.area(shapely.intersection(b, geoms[k]))
                    if a <= 0:
                        continue
                    acc[cn[k] if cn[k] in CLS else "기타"] += a
            tot = len(dd) * res * res
            fld = float((dd["cov"] * res * res).sum())
            outside = tot - fld
            nbsum = sum(acc.values())
            r = dict(fid=fid, res=res, cell_set=cset, own=own, n_cells=len(dd), cell_area=tot, field_share=fld / tot)
            for c, v in acc.items():
                r[f"nb_{c}"] = v / tot
            r["unmapped"] = max(outside - nbsum, 0) / tot
            r["outside"] = outside / tot
            # 같은 분류 / 반대(논<->밭) / 그 외 이웃
            opp = {"논": "밭", "밭": "논"}.get(own)
            r["nb_same"] = acc.get(own, 0.0) / tot if own in acc else 0.0
            r["nb_opp"] = acc.get(opp, 0.0) / tot if opp else np.nan
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(C.OUT / "neighbor_mix.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    s = out[out.cell_set == "label"].groupby("res")[["field_share", "outside", "nb_same", "nb_opp", "nb_시설", "nb_비경지", "unmapped"]].median().round(3)
    print(C.SET or "default", "라벨 셀(추출 포함) 면적 구성 중앙값\n", s)


if __name__ == "__main__":
    main()
