"""10) 수확 필터: PS 필지 NDVI(점유율 가중평균) 10-04 vs 10-07/09. |변화| <= THR 인 필지만 S2 10-08(+4일) 표본으로 인정."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from shapely.geometry import shape
sys.path.insert(0, str(Path(__file__).parent))
import config as C
import s3_extract as X
THR=0.03
feats={str(f["properties"]["ID"]):f for f in json.load(open(C.FIELDS_GEOJSON,encoding="utf8"))["features"]}
t=pd.read_csv(C.DATA/"ext_targets.csv",encoding="utf-8-sig",dtype={"fid":str})
pm=pd.read_csv(C.DATA/"ps_ext_match.csv",dtype={"fid":str}).set_index("fid")
def ps_w(dirp,fid):
    g=shape(feats[fid]["geometry"])
    with rasterio.open(dirp/"sr.tif") as s: a=s.read().astype(float); T=s.transform
    with rasterio.open(dirp/"udm2.tif") as s: u=s.read()
    refl=a/1e4; valid=(a[0]>0)&(u[0]==1); ind=X.indices(refl[1],refl[3],refl[5],refl[7])
    cov=X.cov_grid(g,T,a.shape[1],a.shape[2]); return X.aggregate(cov,valid,ind["ndvi"])["weighted"]
rows=[]
for fid in t.fid:
    if fid not in pm.index: rows.append(dict(fid=fid,ps_1004=np.nan,ps_ext=np.nan,dndvi=np.nan,status="PS 없음(판정불가)")); continue
    a=ps_w(C.DATA/"ps"/fid,fid); b=ps_w(C.DATA/"ps_ext"/fid,fid)
    rows.append(dict(fid=fid,ps_1004=a,ps_ext=b,ps_ext_date=str(pm.loc[fid,"acq"])[:10],dndvi=b-a))
d=pd.DataFrame(rows)
d["status"]=np.where(d.dndvi.isna(),"PS 없음(판정불가)",np.where(d.dndvi.abs()<=THR,"통과","제외(변화 큼)"))
het=pd.read_csv(C.OUT/"field_heterogeneity.csv",encoding="utf-8-sig",dtype={"fid":str})[["fid","sd_in","area_m2","edge_core"]]
d=d.merge(het,on="fid"); d.to_csv(C.OUT/"harvest_filter.csv",index=False,encoding="utf-8-sig")
pd.set_option("display.width",200); print(d.round(3).sort_values("dndvi").to_string(index=False)); print(d.status.value_counts())
