"""5) 시간 일관성·센서 일치도 지표 (정답 없이 계산 가능한 것).
 roughness : 시계열의 각 내부 관측값이 앞뒤 관측의 시간 보간값에서 벗어난 정도 |e| 의 중앙값 / 필지 시계열의 강건 SD(IQR/1.349). 작을수록 매끄러움.
 med_flip  : median 이 가리키는 셀(med_cell)이 연속 관측 사이에 바뀐 비율 (공통 격자, PS·S2)
 agree     : S2 날짜 d 마다 PS(S2 날짜 ±1일, 가장 가까운 날 평균)와 S2 의 필지 간 Pearson r (센서 기울기 무관) / 필지별 날짜 간 상관의 중앙값
 native_gap: 공통 격자 재샘플 vs 촬영 원래 격자 값 차이 (재샘플 영향)"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; O=PATHS.exp_results("timeseries_validation") / "output"; FIG=PATHS.exp_results("timeseries_validation") / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
L=pd.read_csv(O/"ts_long.csv",encoding="utf-8-sig",dtype={"fid":str}); L["t"]=pd.to_datetime(L.t,format="mixed"); plan=pd.read_csv(ROOT/"data"/"ps_download_plan.csv"); plan["acq"]=pd.to_datetime(plan.acq,format="mixed")
METHODS=["mean","median","trimmed","weighted","weighted_50","fixed50","simfix"]
def rough(g):
    g=g.sort_values("t").dropna(subset=["value"]); 
    if len(g)<5: return np.nan
    t=(g.t-g.t.iloc[0]).dt.total_seconds().to_numpy()/86400; y=g.value.to_numpy(); e=[]
    for i in range(1,len(y)-1):
        dt=t[i+1]-t[i-1]
        if dt<=0: continue
        e.append(abs(y[i]-(y[i-1]+(y[i+1]-y[i-1])*(t[i]-t[i-1])/dt)))
    sd=(np.percentile(y,75)-np.percentile(y,25))/1.349
    return np.median(e)/sd if sd>0 and e else np.nan
R=[]
for (s,k,m),g in L[L.sensor.isin(["PS","S2"])].groupby(["sensor","key","method"]): R.append(dict(sensor=s,key=k,method=m,size=g["size"].iloc[0],rough=rough(g),n=len(g)))
R=pd.DataFrame(R); R.to_csv(O/"roughness_by_field.csv",index=False)
tab=R.pivot_table(index=["sensor","method"],columns="size",values="rough",aggfunc="median").assign(전체=R.groupby(["sensor","method"]).rough.median())[["소","중","대","전체"]].round(3)
print("== 시계열 거칠기(중앙값, 작을수록 매끄러움)"); print(tab.reindex(METHODS,level=1).to_string())
# 필지 단위 짝지은 비교: median vs 다른 기법
for s in ("PS","S2"):
    p=R[R.sensor==s].pivot(index="key",columns="method",values="rough")
    print(s,"median 보다 매끄러운 필지 비율:",{m:round((p[m]<p["median"]).mean(),2) for m in METHODS if m!="median"})
# median 셀 flip
Fl=[]
for (s,k),g in L[(L.method=="median")&L.sensor.isin(["PS","S2"])].groupby(["sensor","key"]):
    c=g.sort_values("t").med_cell.to_numpy(); Fl.append(dict(sensor=s,key=k,size=g["size"].iloc[0],flip=(c[1:]!=c[:-1]).mean() if len(c)>1 else np.nan))
Fl=pd.DataFrame(Fl); print("\n== median 셀이 바뀐 비율(연속 관측 간)"); print(Fl.groupby(["sensor","size"]).flip.mean().round(3).unstack())
Fl.to_csv(O/"median_flip.csv",index=False)
# PS-S2 일치
ps=L[L.sensor=="PS"].merge(plan[["key","acq","s2_date","dd"]].rename(columns={"acq":"t"}),on=["key","t"]); ps["s2_date"]=pd.to_datetime(ps.s2_date)
ps=ps.sort_values("dd",key=abs); best=ps.groupby(["key","method","s2_date"]).apply(lambda g:g[g.dd.abs()==g.dd.abs().min()].value.mean(),include_groups=False).rename("ps").reset_index()
s2=L[L.sensor=="S2"].rename(columns={"t":"s2_date","value":"s2"})[["key","fid","size","method","s2_date","s2"]]
J=s2.merge(best,on=["key","method","s2_date"]).dropna(subset=["ps","s2"]); J.to_csv(O/"ps_s2_pairs.csv",index=False)
A=[]
for (m,d),g in J.groupby(["method","s2_date"]):
    if len(g)>=30: A.append(dict(method=m,s2_date=d,n=len(g),r=np.corrcoef(g.ps,g.s2)[0,1],sd_s2=g.s2.std()))
A=pd.DataFrame(A); T=[]
for (m,k),g in J.groupby(["method","key"]):
    if len(g)>=6 and g.ps.std()>0 and g.s2.std()>0: T.append(dict(method=m,key=k,size=g["size"].iloc[0],rt=np.corrcoef(g.ps,g.s2)[0,1]))
T=pd.DataFrame(T); T.to_csv(O/"ps_s2_temporal_r.csv",index=False)
print("\n== PS-S2 일치 (같은 필지 같은 날짜, 센서 기울기 무관 r)"); ag=A.groupby("method").r.agg(["mean","median"]).reindex(METHODS).round(3); ag["날짜수"]=A.groupby("method").size().reindex(METHODS)
ag["필지내_시계열r(중앙)"]=T.groupby("method").rt.median().reindex(METHODS).round(3); print(ag.to_string()); print(T.pivot_table(index="method",columns="size",values="rt",aggfunc="median").reindex(METHODS).round(3).to_string())
A.to_csv(O/"ps_s2_by_date.csv",index=False)
# 재샘플 영향
N=L[L.sensor=="PS_native"].rename(columns={"value":"nat"})[["key","t","method","nat"]]; C=L[L.sensor=="PS"][["key","t","method","value"]]
M=N.merge(C,on=["key","t","method"]); M["gap"]=(M.value-M.nat).abs(); print("\n== 공통 격자 재샘플 vs 원래 격자 |차이| (NDVI)"); print(M.groupby("method").gap.agg(["median",lambda s:s.quantile(.95)]).rename(columns={"<lambda_0>":"p95"}).round(4).to_string())
# --- 그림 1: 거칠기
cols={"mean":"#2a78d6","median":"#eb6834","trimmed":"#1baf7a","weighted":"#eda100","weighted_50":"#898881","fixed50":"#8b5cf6","simfix":"#0b0b0b"}
fig,axes=plt.subplots(1,2,figsize=(13,4.6),sharey=False)
for ax,s in zip(axes,("PS","S2")):
    d=tab.loc[s].reindex(METHODS)
    x=np.arange(3); w=0.11
    for i,m in enumerate(METHODS): ax.bar(x+(i-3)*w,d.loc[m,["소","중","대"]].to_numpy(float),w,color=cols[m],label=m)
    ax.set_xticks(x); ax.set_xticklabels(["소","중","대"]); ax.set_title(f"{s} · 시계열 거칠기(낮을수록 매끄러움)",loc="left"); ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y",color="#e5e4df")
axes[0].legend(frameon=False,fontsize=8,ncol=2); fig.tight_layout(); fig.savefig(FIG/"roughness_by_method.png",dpi=130); plt.close(fig)
# --- 그림 2: 예시 시계열 (PS, median과 mean 차이가 큰 필지 4개)
P=L[(L.sensor=="PS")&L.method.isin(["mean","median"])].pivot_table(index=["key","t"],columns="method",values="value").dropna(); dif=(P["mean"]-P["median"]).abs().groupby("key").mean().sort_values(ascending=False)
ex=dif.index[:4].tolist(); fig,axes=plt.subplots(2,2,figsize=(14,7.5))
for ax,k in zip(axes.ravel(),ex):
    for m in ("mean","median","trimmed","simfix"):
        g=L[(L.sensor=="PS")&(L.key==k)&(L.method==m)].sort_values("t"); ax.plot(g.t,g.value,"-",lw=1.2,color=cols[m],label=f"PS {m}",alpha=.9)
    g=L[(L.sensor=="S2")&(L.key==k)&(L.method=="weighted")].sort_values("t"); ax.plot(g.t,g.value,"s",ms=6,color="#0b0b0b",label="S2 weighted",zorder=5)
    a=L[(L.key==k)].area_m2.iloc[0]; ax.set_title(f"{k.replace('_',', ')} · {a:,.0f} m²",loc="left",fontsize=10); ax.spines[["top","right"]].set_visible(False); ax.grid(color="#e5e4df"); ax.tick_params(axis="x",labelrotation=30)
axes[0,0].legend(frameon=False,fontsize=8); fig.suptitle("PS 시계열 예시 — mean과 median 값이 가장 크게 어긋난 필지 4개 (NDVI)"); fig.tight_layout(rect=(0,0,1,.95)); fig.savefig(FIG/"example_series.png",dpi=130); plt.close(fig)
