"""4) 204필지 x (PS 촬영, S2 날짜) NDVI 시계열에서 대표값 7종 추출. 필지 경계 = 클립 경계(ps_caps_meta.b), 원본 래스터는 자르지 않고 전체 격자에서 추출.
기법: mean, median, trimmed(20%), weighted, weighted_50, fixed50(고정 셀집합: 점유율>=50% & 90%이상 날짜 유효), simfix(고정 셀집합: 시계열 상관>=0.8)
산출: output/ts_long.csv (sensor,fid,size,t,method,value,n_valid,med_cell) """
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd, rasterio, shapely
from scipy.stats import trim_mean
from rasterio.warp import transform_geom, Resampling, reproject
from rasterio.transform import Affine
from shapely import wkt
from shapely.geometry import shape, mapping
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data"; O=PATHS.exp_results("timeseries_validation") / "output"; O.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT.parent/"real_satellite_validation"/"src")); import s3_extract as X
sys.path.insert(0,str(ROOT.parent/"skysat_grid_analysis"/"src")); import config as C
METHODS=["mean","median","trimmed","weighted","weighted_50","fixed50","simfix"]
def ndvi(N,R):
    with np.errstate(all="ignore"): return (N-R)/(N+R)
def methods_for_series(cov,V,fixed50,simfix):
    """V: ncell x ndate (nan=무효), cov: ncell. 날짜별 7종 값 + median 셀 index"""
    out=[]
    for j in range(V.shape[1]):
        x=V[:,j]; v=(cov>1e-9)&np.isfinite(x); r={m:np.nan for m in METHODS}; r["n_valid"]=int(v.sum()); r["med_cell"]=-1
        if v.sum()>0:
            xv,cv=x[v],cov[v]; r["mean"]=xv.mean(); r["median"]=np.median(xv); r["trimmed"]=trim_mean(xv,0.2) if len(xv)>=5 else xv.mean()
            r["weighted"]=(cv*xv).sum()/cv.sum(); m5=cv>=0.5; r["weighted_50"]=(cv[m5]*xv[m5]).sum()/cv[m5].sum() if m5.any() else r["weighted"]
            idx=np.where(v)[0]; r["med_cell"]=int(idx[np.argsort(xv)[len(xv)//2]])
            for nm,F in (("fixed50",fixed50),("simfix",simfix)):
                f=F&v
                r[nm]=(cov[f]*x[f]).sum()/cov[f].sum() if f.any() else r["weighted"]
        out.append(r)
    return out
def fixed_sets(cov,V):
    ok=np.isfinite(V); frac=ok.mean(axis=1); base=(cov>1e-9)&(frac>=0.9)
    fixed50=base&(cov>=0.5)
    if fixed50.sum()==0: fixed50=base.copy()
    curve=np.nanmedian(np.where((cov>1e-9)[:,None],V,np.nan),axis=0); simfix=np.zeros(len(cov),bool); cor=np.full(len(cov),np.nan)
    for i in np.where(base)[0]:
        m=np.isfinite(V[i])&np.isfinite(curve)
        if m.sum()>=4 and V[i][m].std()>0 and curve[m].std()>0: cor[i]=np.corrcoef(V[i][m],curve[m])[0,1]
    simfix=base&(cor>=0.8)
    if simfix.sum()<3:
        k=max(3,int(0.3*base.sum())); order=np.argsort(-np.nan_to_num(cor,nan=-9)); simfix=np.zeros(len(cov),bool); simfix[order[:k]]=True; simfix&=base if base.sum()>=3 else simfix
    return fixed50,simfix
caps=pd.read_csv(D/"ps_caps_meta.csv"); first=caps.drop_duplicates("key").set_index("key").b
F=pd.read_csv(D/"fields_204.csv",dtype={"fid":str}); plan=pd.read_csv(D/"ps_download_plan.csv"); plan["acq"]=pd.to_datetime(plan.acq)
rows=[]; skipped=[]
# ---------- PS  (촬영마다 클립 격자가 달라서 필지별 공통 3m UTM 격자로 최근접 재샘플 + 원래 격자 추출(native) 병행)
for r in F.itertuples():
    g=wkt.loads(first[r.key]); gu=shape(transform_geom("EPSG:4326",C.CRS,mapping(g))); folder=D/"ps"/r.key.replace(".","p"); P=plan[plan.key==r.key].sort_values("acq")
    x0,y0,x1,y1=gu.bounds; bx0,by0=np.floor((x0-15)/3)*3,np.floor((y0-15)/3)*3; bx1,by1=np.ceil((x1+15)/3)*3,np.ceil((y1+15)/3)*3
    W,H=int((bx1-bx0)/3),int((by1-by0)/3); Tc=Affine(3,0,bx0,0,-3,by1); obs=[]
    for c in P.itertuples():
        try:
            with rasterio.open(folder/f"{c.id}_sr.tif") as s: a=s.read().astype(float); T=s.transform
            with rasterio.open(folder/f"{c.id}_udm2.tif") as s: u=s.read(1)
        except Exception: skipped.append((r.key,c.id,"read")); continue
        v=ndvi(a[7]/1e4,a[5]/1e4); v=np.where((a[0]>0)&(u==1)&np.isfinite(v),v,np.nan).astype(np.float32)
        # native: 촬영 자체 격자에서 날짜별 기법
        covn=X.cov_grid(g,T,*v.shape).ravel(); rn=methods_for_series(covn,v.ravel()[:,None],np.zeros(covn.size,bool),np.zeros(covn.size,bool))[0]
        for m in ("mean","median","trimmed","weighted","weighted_50"): rows.append(dict(sensor="PS_native",key=r.key,fid=r.fid,size=r.size,area_m2=r.area_m2,t=c.acq,method=m,value=rn[m],n_valid=rn["n_valid"],med_cell=-1))
        # common grid
        o=np.full((H,W),np.nan,np.float32); reproject(v,o,src_transform=T,src_crs="EPSG:4326",src_nodata=np.nan,dst_transform=Tc,dst_crs=C.CRS,dst_nodata=np.nan,resampling=Resampling.nearest)
        obs.append((c.acq,o.ravel()))
    if len(obs)<3: continue
    cov=X.cov_grid(gu,Tc,H,W).ravel(); V=np.stack([o[1] for o in obs],axis=1); f50,sf=fixed_sets(cov,V); res=methods_for_series(cov,V,f50,sf)
    for o,rr in zip(obs,res):
        for m in METHODS: rows.append(dict(sensor="PS",key=r.key,fid=r.fid,size=r.size,area_m2=r.area_m2,t=o[0],method=m,value=rr[m],n_valid=rr["n_valid"],med_cell=rr["med_cell"]))
print("PS 필지",F.shape[0],"행",len(rows),"스킵",len(skipped),flush=True)
# ---------- S2
sc=pd.read_csv(D/"s2_scenes.csv"); sc["date"]=pd.to_datetime(sc.date); arrs={}
for r in sc.itertuples():
    d=D/"s2"/r.scene; a={}
    for b in ("B04","B08","SCL"):
        with rasterio.open(d/f"{b}.tif") as s:
            a[b]=s.read(1)
            if b=="B04": T=s.transform   # 10m 격자 기준(SCL 은 20m 이라 별도 재투영)
    arrs[r.scene]=(a,T)
nrows=len(rows)
for r in F.itertuples():
    g=shape(transform_geom("EPSG:4326",C.CRS,mapping(wkt.loads(first[r.key]))))
    perdate={}
    for s_ in sc.itertuples():
        a,T=arrs[s_.scene]; x0,y0,x1,y1=g.bounds
        c0=int((x0-T.c)//T.a)-2; c1=int((x1-T.c)//T.a)+3; r0=int((T.f-y1)//-T.e)-2; r1=int((T.f-y0)//-T.e)+3
        H,W=a["B04"].shape
        if c0<0 or r0<0 or c1>W or r1>H: continue
        sub=lambda b:a[b][r0:r1,c0:c1]; Ts=T*Affine.translation(c0,r0)
        red=(sub("B04").astype(float)-1000)/1e4 if float(s_.baseline)>=4 else sub("B04").astype(float)/1e4; nir=(sub("B08").astype(float)-1000)/1e4 if float(s_.baseline)>=4 else sub("B08").astype(float)/1e4
        nodata=(sub("B04")==0)|(sub("B08")==0)
        scl10=np.zeros(red.shape,np.uint8)
        with rasterio.open(D/"s2"/s_.scene/"SCL.tif") as sr: reproject(sr.read(1),scl10,src_transform=sr.transform,src_crs=sr.crs,dst_transform=Ts,dst_crs=sr.crs,resampling=Resampling.nearest)
        valid=~nodata&~np.isin(scl10,C.SCL_BAD); cov=X.cov_grid(g,Ts,*red.shape); touched=cov>1e-9
        if touched.sum()==0 or nodata[touched].any(): continue
        if (~valid[touched]).any(): continue   # 필지 접촉 셀에 구름/그림자/NoData가 하나라도 있으면 그 날짜 제외
        perdate[s_.date]=(np.where(valid,ndvi(nir,red),np.nan).ravel(),cov.ravel())
    if len(perdate)<3: continue
    ds=sorted(perdate); cov=perdate[ds[0]][1]; V=np.stack([perdate[d][0] for d in ds],axis=1)
    f50,sf=fixed_sets(cov,V); res=methods_for_series(cov,V,f50,sf)
    for d,rr in zip(ds,res):
        for m in METHODS: rows.append(dict(sensor="S2",key=r.key,fid=r.fid,size=r.size,area_m2=r.area_m2,t=d,method=m,value=rr[m],n_valid=rr["n_valid"],med_cell=rr["med_cell"]))
L=pd.DataFrame(rows); L.to_csv(O/"ts_long.csv",index=False,encoding="utf-8-sig")
print("S2 행",len(L)-nrows,"| S2 필지",L[L.sensor=="S2"].key.nunique(),"| PS 필지",L[L.sensor=="PS"].key.nunique())
print(L[L.method=="mean"].groupby(["sensor","size"]).agg(필지=("key","nunique"),관측=("t","count")).to_string())
print("S2 날짜별 사용 가능 필지:",L[(L.sensor=="S2")&(L.method=="mean")].groupby("t").key.nunique().to_dict())
