"""8) 필지 내부 이질성(GT 기준): SkySat 0.5m NDVI 의 필지 내부 표준편차, 변동계수, 가장자리(안쪽 5m 링) vs 중심부 평균 차이."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_geom
from scipy import ndimage
from shapely.geometry import mapping, shape
sys.path.insert(0, str(Path(__file__).parent))
import config as C
sel=pd.read_csv(C.SELECTION,encoding="utf-8-sig",dtype={"fid":str})
feats={str(f["properties"]["ID"]):f for f in json.load(open(C.FIELDS_GEOJSON,encoding="utf8"))["features"]}
rows=[]
for r in sel.itertuples():
    g=shape(transform_geom("EPSG:4326",C.CRS,feats[r.fid]["geometry"])); x0,y0,x1,y1=g.bounds
    b=(np.floor((x0-20)/60)*60,np.floor((y0-20)/60)*60,np.ceil((x1+20)/60)*60,np.ceil((y1+20)/60)*60)
    W,H=int(round((b[2]-b[0])/0.5)),int(round((b[3]-b[1])/0.5)); T=Affine(0.5,0,b[0],0,-0.5,b[3])
    ins=rasterize([(mapping(g),1)],(H,W),transform=T,fill=0,dtype="uint8").astype(bool)
    a=np.full((H,W),np.nan,np.float32)
    with rasterio.open(C.GT_DIR/r.fid/"ndvi.tif") as s:
        reproject(s.read(1),a,src_transform=s.transform,src_crs=s.crs,src_nodata=np.nan,dst_transform=T,dst_crs=C.CRS,dst_nodata=np.nan,resampling=Resampling.nearest)
    v=ins&np.isfinite(a); dist=ndimage.distance_transform_edt(ins)*0.5
    core=v&(dist>5); edge=v&(dist<=5)
    rows.append(dict(fid=r.fid,sky_day=str(r.acquired)[:10],area_m2=r.area_m2,gt_mean=a[v].mean(),sd_in=a[v].std(),cv=a[v].std()/a[v].mean(),
                     p90_p10=np.percentile(a[v],90)-np.percentile(a[v],10),edge_core=(a[edge].mean()-a[core].mean()) if core.sum()>20 and edge.sum()>20 else np.nan))
d=pd.DataFrame(rows); d.to_csv(C.OUT/"field_heterogeneity.csv",index=False,encoding="utf-8-sig")
pd.set_option("display.width",200)
print(d[["area_m2","gt_mean","sd_in","cv","p90_p10","edge_core"]].describe().round(3))
print("상관(필지 내부 SD vs 면적):",round(d.sd_in.corr(d.area_m2,method="spearman"),2),"| vs GT평균:",round(d.sd_in.corr(d.gt_mean,method="spearman"),2))
s2f=set(pd.read_csv(C.DATA/"s2_match.csv",encoding="utf-8-sig",dtype={"fid":str}).fid)
print("\n기존 S2 10필지의 내부 SD:",d[d.fid.isin(s2f)].sd_in.round(3).tolist(),"(전체 중앙값",round(d.sd_in.median(),3),")")
for q in (0.5,0.67,0.75):
    t=d.sd_in.quantile(q); h=d[d.sd_in>=t]
    print(f"상위 {int((1-q)*100)}% 기준 SD>={t:.3f}: {len(h)}필지 (10-04 촬영 {int((h.sky_day=='2026-10-04').sum())}, <1500m² {int((h.area_m2<1500).sum())})")
