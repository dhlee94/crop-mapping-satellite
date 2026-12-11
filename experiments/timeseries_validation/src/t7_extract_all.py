"""7) FarmMap 안성 전체 폴리곤에서 S2 14일 NDVI 시계열 7기법 추출 (이미 받은 S2 윈도 사용, 필지로 미리 자르지 않음).
날짜 포함 조건: 필지 접촉 셀에 구름/그림자/NoData 없음(SCL). 산출: output/all_meta.csv, output/all_ts.npz (method -> [필드, 날짜])"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, rasterio, geopandas as gpd
from rasterio.warp import Resampling, reproject
from rasterio.transform import Affine
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data"; O=PATHS.exp_results("timeseries_validation") / "output"
sys.path.insert(0,str(ROOT.parent/"real_satellite_validation"/"src")); import s3_extract as X
sys.path.insert(0,str(ROOT.parent/"skysat_grid_analysis"/"src")); import config as C
sys.path.insert(0,str(Path(__file__).parent)); import tslib as T
SCL_BAD=C.SCL_BAD; METHODS=T.METHODS
gdf=gpd.read_file(PATHS.FARMMAP_RAW/"farmmap2026_anseong_seoun.geojson").to_crs(C.CRS); gdf["fid"]=gdf.ID.astype(str)
gdf=gdf[gdf.geometry.notna()&~gdf.geometry.is_empty].reset_index(drop=True); gdf["area_m2"]=gdf.geometry.area; print("폴리곤",len(gdf),flush=True)
sc=pd.read_csv(D/"s2_scenes.csv"); sc["date"]=pd.to_datetime(sc.date); dates=sorted(sc.date.unique()); didx={d:i for i,d in enumerate(dates)}
# 장면별 NDVI + 유효 마스크 (10m 윈도 격자, SCL 은 한 번만 재투영)
S=[]
for r in sc.itertuples():
    d=D/"s2"/r.scene
    with rasterio.open(d/"B04.tif") as s: red=s.read(1).astype(float); Tm=s.transform
    with rasterio.open(d/"B08.tif") as s: nir=s.read(1).astype(float)
    off=1000.0 if float(r.baseline)>=4 else 0.0; nodata=(red==0)|(nir==0)
    scl=np.zeros(red.shape,np.uint8)
    with rasterio.open(d/"SCL.tif") as s: reproject(s.read(1),scl,src_transform=s.transform,src_crs=s.crs,dst_transform=Tm,dst_crs=s.crs,resampling=Resampling.nearest)
    valid=~nodata&~np.isin(scl,SCL_BAD); nd=X.ndvi if hasattr(X,"ndvi") else None
    with np.errstate(all="ignore"): v=((nir-off)-(red-off))/((nir-off)+(red-off))
    S.append((didx[r.date],Tm,np.where(valid,v,np.nan),valid,nodata))
print("장면 로드",len(S),flush=True)
nd=len(dates); N=len(gdf); out={m:np.full((N,nd),np.nan,np.float32) for m in METHODS}; nvalid=np.zeros(N,int); ncell=np.zeros(N,int); t0=time.time()
for i,g in enumerate(gdf.geometry):
    x0,y0,x1,y1=g.bounds; covc={}; per={}
    for (di,Tm,V,valid,nodata) in S:
        H,W=V.shape; c0=int((x0-Tm.c)//Tm.a)-2; c1=int((x1-Tm.c)//Tm.a)+3; r0=int((Tm.f-y1)//-Tm.e)-2; r1=int((Tm.f-y0)//-Tm.e)+3
        if c0<0 or r0<0 or c1>W or r1>H: continue
        key=(round(Tm.c,3),round(Tm.f,3))
        if key not in covc: covc[key]=X.cov_grid(g,Tm*Affine.translation(c0,r0),r1-r0,c1-c0).ravel()
        cov=covc[key]; tch=cov>1e-9
        if tch.sum()==0: continue
        vs=valid[r0:r1,c0:c1].ravel(); nd_=nodata[r0:r1,c0:c1].ravel()
        if nd_[tch].any() or (~vs[tch]).any(): continue
        per[di]=(V[r0:r1,c0:c1].ravel(),cov)
    if not per: continue
    ds=sorted(per); cov=per[ds[0]][1]; M=np.stack([per[d][0] for d in ds],axis=1)
    f50,sf=T.fixed_sets(cov,M); res=T.methods_for_series(cov,M,f50,sf); nvalid[i]=len(ds); ncell[i]=int((cov>1e-9).sum())
    for d,rr in zip(ds,res):
        for m in METHODS: out[m][i,d]=rr[m]
    if i%1000==0: print(i,"/",N,f"{time.time()-t0:.0f}s",flush=True)
meta=gdf[["fid","CLSF_NM","area_m2"]].copy(); meta["n_dates"]=nvalid; meta["n_cells"]=ncell; meta.to_csv(O/"all_meta.csv",index=False,encoding="utf-8-sig")
np.savez_compressed(O/"all_ts.npz",dates=np.array([str(d)[:10] for d in dates]),**out)
print("완료. 유효 날짜 수 분포:",pd.Series(nvalid).describe().round(1).to_dict()); print(meta.CLSF_NM.value_counts().to_dict())
