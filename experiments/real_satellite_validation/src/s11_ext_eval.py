"""11) 고편차 필지(내부 SD>=0.105) 평가. 
집합: S2_pm2d(±2일, 기존 S2 중 고편차 4) / S2_ext(+4일, 수확필터 통과 11) / S2_all15(참고, 두 표본 합산 — 날짜차 혼재) /
      PS_hi(PS 59필지 중 고편차) / PS_same15(S2_all15 와 같은 필지의 PS 10-04 값, 센서효과 분리용 - 해당 필지 중 PS 보유분)
출력: output/extract_long_ext.csv, output/metrics_highhet.csv, figures/scatter_highhet_ndvi.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rasterio.warp import Resampling, reproject, transform_geom
from shapely.geometry import shape
sys.path.insert(0, str(Path(__file__).parent))
import config as C
import s3_extract as X
import s6_calibrated as S6
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
METHODS=["mean","median","weighted","weighted_50"]
feats={str(f["properties"]["ID"]):f for f in json.load(open(C.FIELDS_GEOJSON,encoding="utf8"))["features"]}
sel=pd.read_csv(C.SELECTION,encoding="utf-8-sig",dtype={"fid":str}).set_index("fid")
hf=pd.read_csv(C.OUT/"harvest_filter.csv",encoding="utf-8-sig",dtype={"fid":str})
het=pd.read_csv(C.OUT/"field_heterogeneity.csv",encoding="utf-8-sig",dtype={"fid":str}).set_index("fid")
def s2_cells_ext(fid,g):
    d=C.DATA/"s2_ext"/fid
    with rasterio.open(d/"B04.tif") as s: T,shp,tags=s.transform,s.shape,s.tags()
    arr={b:rasterio.open(d/f"{b}.tif").read(1).astype(float) for b in ("B02","B03","B04","B08")}
    bad=np.zeros(shp,bool)
    for b in arr: bad|=arr[b]<=0
    off=-1000.0 if float(tags.get("baseline","5"))>=4 else 0.0
    refl={b:(arr[b]+off)/1e4 for b in arr}
    scl=np.zeros(shp,np.uint8)
    with rasterio.open(d/"SCL.tif") as s: reproject(s.read(1),scl,src_transform=s.transform,src_crs=s.crs,dst_transform=T,dst_crs=s.crs,resampling=Resampling.nearest)
    valid=~bad&~np.isin(scl,C.SCL_BAD)
    return T,X.cov_grid(g,T,*shp),valid,X.indices(refl["B02"],refl["B03"],refl["B04"],refl["B08"])
rows=[]
for fid in hf.fid:
    g=shape(transform_geom("EPSG:4326",C.CRS,feats[fid]["geometry"])); gt=X.gt_values(fid,g)
    T,cov,valid,ind=s2_cells_ext(fid,g)
    for n in C.INDICES:
        r=X.aggregate(cov,valid,ind[n])
        for m in X.METHODS: rows.append(dict(sensor="S2ext",fid=fid,index=n,method=m,value=r[m],gt_mean=gt[n][0],gt_median=gt[n][1],area_m2=float(sel.loc[fid,"area_m2"]),n_touched=r["n_touched"],n_valid=r["n_valid"],n_50=r["n_50"]))
E=pd.DataFrame(rows); E["gt"]=np.where(E.method=="median",E.gt_median,E.gt_mean); E.to_csv(C.OUT/"extract_long_ext.csv",index=False,encoding="utf-8-sig")
L=pd.read_csv(C.OUT/"extract_long.csv",encoding="utf-8-sig",dtype={"fid":str})
hi=set(het[het.sd_in>=0.105].index); s2old=set(L[L.sensor=="S2"].fid)&hi
passed=set(hf[hf.status=="통과"].fid); allext=set(hf.fid)
Ssets={"S2 ±2일(고편차 4)":L[(L.sensor=="S2")&L.fid.isin(s2old)],
       "S2 +4일(수확필터 통과 11)":E[E.fid.isin(passed)],
       "S2 합계 15(날짜차 혼재, 참고)":pd.concat([L[(L.sensor=="S2")&L.fid.isin(s2old)],E[E.fid.isin(passed)]]),
       "PS 고편차(59필지 중)":L[(L.sensor=="PS")&L.fid.isin(hi)],}
ps15=L[(L.sensor=="PS")&L.fid.isin(s2old|passed)]; Ssets["PS 같은 15필지"]=ps15
out=[]
for k,v in Ssets.items():
    for n in C.INDICES:
        for m in METHODS:
            x=v[(v["index"]==n)&(v.method==m)].dropna(subset=["value"]); p,g=x.value.to_numpy(float),x["gt"].to_numpy(float)
            if len(p)<4: continue
            a,b=np.polyfit(g,p,1); ub=np.sqrt(np.mean(((p-p.mean())-(g-g.mean()))**2)); cal=S6.loo_cal_rmse(p,g); sd=g.std()
            out.append(dict(set=k,index=n,method=m,n=len(p),r=np.corrcoef(p,g)[0,1],rho=pd.Series(p).corr(pd.Series(g),method="spearman"),slope=a,bias=p.mean()-g.mean(),ubrmse=ub,nubrmse=ub/sd,cal_nrmse=cal/sd,sd_gt=sd,sd_pred=p.std()))
M=pd.DataFrame(out); M.to_csv(C.OUT/"metrics_highhet.csv",index=False,encoding="utf-8-sig")
pd.set_option("display.width",230,"display.max_columns",30)
print(M[M["index"]=="ndvi"].set_index(["set","method"])[["n","r","rho","slope","bias","nubrmse","cal_nrmse","sd_gt","sd_pred"]].round(3))
print(); print(M[M.method.isin(["mean","weighted","weighted_50"])&M.set.str.startswith("S2 합계")].pivot_table(index="index",columns="method",values=["r","nubrmse","cal_nrmse"]).round(2))
# 산점도 (S2 합계 15, NDVI)
v=Ssets["S2 합계 15(날짜차 혼재, 참고)"]; fig,axes=plt.subplots(1,4,figsize=(18,4.9)); old=s2old
for ax,m in zip(axes,METHODS):
    x=v[(v["index"]=="ndvi")&(v.method==m)]
    for lab,sub,c,mk in (("±2일 (n=4)",x[x.fid.isin(old)],"#2a78d6","o"),("+4일 수확필터 통과 (n=11)",x[~x.fid.isin(old)],"#eb6834","s")):
        ax.scatter(sub["gt"],sub.value,s=50,color=c,marker=mk,edgecolor="#fcfcfb",linewidth=1.2,label=lab,zorder=3)
    lo=min(x["gt"].min(),x.value.min())-.03; hi_=max(x["gt"].max(),x.value.max())+.03
    ax.plot([lo,hi_],[lo,hi_],ls="--",color="#898881",lw=1,label="1:1"); a,b=np.polyfit(x["gt"],x.value,1); ax.plot([lo,hi_],[a*lo+b,a*hi_+b],color="#0b0b0b",lw=1.6,label="회귀선")
    mt=M[(M.set=="S2 합계 15(날짜차 혼재, 참고)")&(M["index"]=="ndvi")&(M.method==m)].iloc[0]
    ax.text(.04,.96,f"r={mt.r:.3f} ρ={mt.rho:.3f}\nubRMSE(정규화)={mt.nubrmse:.2f}\n보정 RMSE(정규화)={mt.cal_nrmse:.2f}\n기울기={mt.slope:.2f}  n={int(mt.n)}",transform=ax.transAxes,va="top",fontsize=9,bbox=dict(boxstyle="round",fc="#fcfcfb",ec="#d9d8d3"))
    ax.set_xlim(lo,hi_); ax.set_ylim(lo,hi_); ax.set_aspect("equal"); ax.set_title(f"S2 · {m}",loc="left",fontsize=11); ax.set_xlabel("SkySat 0.5m GT (NDVI)"); ax.spines[["top","right"]].set_visible(False); ax.grid(color="#e5e4df")
axes[0].set_ylabel("S2 NDVI"); axes[0].legend(frameon=False,fontsize=8,loc="lower right"); fig.suptitle("고편차 필지(내부 SD ≥ 0.105) — SkySat GT vs 실제 S2 NDVI",fontsize=12); fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(C.FIG/"scatter_highhet_ndvi_S2.png",dpi=130)
