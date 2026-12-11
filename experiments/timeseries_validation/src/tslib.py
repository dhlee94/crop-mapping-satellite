"""t4_extract 에서 가져온 공용 함수 (기법 7종)"""
import numpy as np
from scipy.stats import trim_mean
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


def dfilt_sets(cov,V,z_thr=3.0,frac_thr=0.25,floor=0.02,min_cells=5):
    """셀 단위 Δ 분포 기반 제외. 연속 날짜 구간마다 필지 안 셀들의 Δ=V[:,j+1]-V[:,j] 분포(중앙값, MAD)로 로버스트 z 를 구하고,
    |z|>z_thr 인 구간 비율이 frac_thr 보다 큰 셀을 필지 전체에서 고정 제외. MAD 는 floor 아래로 내려가지 않게 하한(균질 필지의 과잉 제외 방지).
    반환: kept(bool[ncell]), 제외된 셀 비율"""
    ok=np.isfinite(V); base=(cov>1e-9)&(ok.mean(axis=1)>=0.9)
    if base.sum()<min_cells or V.shape[1]<3: return base.copy(),0.0
    D=V[:,1:]-V[:,:-1]; out=np.zeros(D.shape,bool); valid=np.isfinite(D)&base[:,None]
    for j in range(D.shape[1]):
        d=D[valid[:,j],j]
        if len(d)<min_cells: continue
        med=np.median(d); s=max(1.4826*np.median(np.abs(d-med)),floor)
        out[:,j]=valid[:,j]&(np.abs((D[:,j]-med)/s)>z_thr)
    frac=out.sum(axis=1)/np.maximum(valid.sum(axis=1),1); kept=base&(frac<=frac_thr)
    if kept.sum()<3: return base.copy(),0.0
    return kept,1-kept.sum()/base.sum()

def dfilt_values(cov,V,kept):
    """날짜별 dfilt(가중평균) / dfilt50(점유율>=50% 셀만) 값"""
    a=np.full(V.shape[1],np.nan); b=np.full(V.shape[1],np.nan)
    for j in range(V.shape[1]):
        x=V[:,j]; v=(cov>1e-9)&np.isfinite(x)
        if not v.any(): continue
        k=kept&v; k=k if k.any() else v
        a[j]=(cov[k]*x[k]).sum()/cov[k].sum(); k5=k&(cov>=0.5); b[j]=(cov[k5]*x[k5]).sum()/cov[k5].sum() if k5.any() else a[j]
    return a,b
