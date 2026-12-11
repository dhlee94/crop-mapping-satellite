"""8) S2 전체 7,383필지: 대표값 기법별 시계열 특징 -> XGBoost 5-fold(3회 반복).
 (A) 이진: 논 vs 밭 (n=5,682)  지표 ROC-AUC, PR-AUC(밭 양성)   (B) 6종 분류: macro-F1, accuracy (class-balanced 가중)
 필지 크기(면적 3분위)별 성능은 repeat 0 의 OOF 예측으로 계산. 기법 간 차이의 신뢰구간은 필지 단위 부트스트랩(OOF 예측 재표본).
 특징: 14개 날짜 NDVI(결측 NaN 허용). 면적은 특징에 넣지 않음(기법 효과만 분리), 면적만 쓴 베이스라인은 별도."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
ROOT=Path(__file__).resolve().parents[1]; O=PATHS.exp_results("timeseries_validation") / "output"; FIG=PATHS.exp_results("timeseries_validation") / "figures"
METHODS=["mean","median","trimmed","weighted","weighted_50","fixed50","simfix"]
meta=pd.read_csv(O/"all_meta.csv",encoding="utf-8-sig"); Z=np.load(O/"all_ts.npz"); feats={m:Z[m] for m in METHODS}
meta["size"]=pd.qcut(meta.area_m2,3,labels=["소","중","대"]); print("면적 3분위 경계:",meta.area_m2.quantile([1/3,2/3]).round(0).tolist())
sel=meta[meta.CLSF_NM.isin(["논","밭"])].index.to_numpy(); yb=(meta.loc[sel,"CLSF_NM"]=="밭").astype(int).to_numpy()
classes=sorted(meta.CLSF_NM.unique()); ym=meta.CLSF_NM.map({c:i for i,c in enumerate(classes)}).to_numpy()
def xgb(multi): return XGBClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,n_jobs=6,verbosity=0,random_state=0,eval_metric="mlogloss" if multi else "logloss")
def run(Xall,idx,y,multi,repeats=3):
    X=Xall[idx]; sc=[]; oof=None
    for rep in range(repeats):
        o=np.zeros((len(y),len(classes))) if multi else np.zeros(len(y))
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(X,y):
            m=xgb(multi); 
            if multi: m.fit(X[tr],y[tr],sample_weight=compute_sample_weight("balanced",y[tr])); p=m.predict_proba(X[te]); o[te]=p
            else:
                m.set_params(scale_pos_weight=(y[tr]==0).sum()/(y[tr]==1).sum()); m.fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]; o[te]=p
            if multi: sc.append(dict(rep=rep,f1=f1_score(y[te],p.argmax(1),average="macro"),acc=accuracy_score(y[te],p.argmax(1))))
            else: sc.append(dict(rep=rep,auc=roc_auc_score(y[te],p),ap=average_precision_score(y[te],p)))
        if rep==0: oof=o
    return pd.DataFrame(sc),oof
import time; t0=time.time(); RB={}; RM={}; OB={}; OM={}
area=meta[["area_m2"]].to_numpy()
for name,Xa in [("면적만",area)]+[(m,feats[m]) for m in METHODS]:
    RB[name],OB[name]=run(Xa,sel,yb,False); RM[name],OM[name]=run(Xa,np.arange(len(meta)),ym,True); print(name,f"{time.time()-t0:.0f}s",flush=True)
np.savez_compressed(O/"xgb_all_oof.npz",**{f"bin_{k}":v for k,v in OB.items()},**{f"multi_{k}":v for k,v in OM.items()})
rows=[]
for k in RB: rows.append(dict(model=k,auc=RB[k].auc.mean(),auc_fold_sd=RB[k].auc.std(),ap=RB[k].ap.mean(),f1_macro=RM[k].f1.mean(),f1_fold_sd=RM[k].f1.std(),acc=RM[k].acc.mean()))
R=pd.DataFrame(rows); R.to_csv(O/"xgb_all_summary.csv",index=False,encoding="utf-8-sig"); pd.set_option("display.width",200); print(R.round(4).to_string(index=False))
# 필지 단위 부트스트랩 (repeat0 OOF)
rng=np.random.default_rng(0); B=1000; n=len(sel); ybs=yb; ms=meta.loc[sel,"size"].to_numpy()
def boot(fn,names,ref="mean"):
    out={}
    idxs=[rng.integers(0,n,n) for _ in range(B)]
    for k in names:
        d=[fn(ybs[i],OB[k][i])-fn(ybs[i],OB[ref][i]) for i in idxs]; out[k]=(np.mean(d),np.percentile(d,2.5),np.percentile(d,97.5))
    return out
print("\n논/밭 AUC 차이 (vs mean, 필지 부트스트랩 95% CI):")
for k,v in boot(roc_auc_score,[m for m in METHODS if m!="mean"]).items(): print(f"  {k:12s} {v[0]:+.4f}  [{v[1]:+.4f}, {v[2]:+.4f}]")
print("\n논/밭 PR-AUC 차이 (vs mean):")
for k,v in boot(average_precision_score,[m for m in METHODS if m!="mean"]).items(): print(f"  {k:12s} {v[0]:+.4f}  [{v[1]:+.4f}, {v[2]:+.4f}]")
# 크기별 (repeat0 OOF)
S=[]
for k in OB:
    for s in ["소","중","대"]:
        m=(ms==s); S.append(dict(model=k,size=s,auc=roc_auc_score(yb[m],OB[k][m]),f1=f1_score(ym[(meta["size"]==s).to_numpy()],OM[k][(meta["size"]==s).to_numpy()].argmax(1),average="macro"),n=int(m.sum())))
S=pd.DataFrame(S); S.to_csv(O/"xgb_all_by_size.csv",index=False,encoding="utf-8-sig"); print("\n크기별 AUC(논/밭, repeat0 OOF):"); print(S.pivot(index="model",columns="size",values="auc").reindex(["면적만"]+METHODS)[["소","중","대"]].round(4).to_string())
print("\n크기별 macro-F1(6종):"); print(S.pivot(index="model",columns="size",values="f1").reindex(["면적만"]+METHODS)[["소","중","대"]].round(4).to_string())
print("\n크기별 표본 수:",meta.groupby("size").size().to_dict(),"| 논/밭 중 밭 비율:",meta.loc[sel].groupby("size").apply(lambda g:(g.CLSF_NM=="밭").mean(),include_groups=False).round(2).to_dict())
# 그림
cols={"mean":"#2a78d6","median":"#eb6834","trimmed":"#1baf7a","weighted":"#eda100","weighted_50":"#898881","fixed50":"#8b5cf6","simfix":"#0b0b0b"}
fig,ax=plt.subplots(1,2,figsize=(13,4.6))
for a,col,tt in ((ax[0],"auc","논 vs 밭 ROC-AUC (크기별)"),(ax[1],"f1","6종 분류 macro-F1 (크기별)")):
    x=np.arange(3); w=0.115
    for i,m in enumerate(METHODS): a.bar(x+(i-3)*w,[S[(S.model==m)&(S["size"]==s)][col].iloc[0] for s in ["소","중","대"]],w,color=cols[m],label=m)
    base=[S[(S.model=="면적만")&(S["size"]==s)][col].iloc[0] for s in ["소","중","대"]]; a.plot(x,base,"k_",ms=22,mew=2,label="면적만")
    allv=S[S.model.isin(METHODS)][col]; a.set_ylim(max(0,allv.min()-0.06),min(1,allv.max()+0.03)); a.set_xticks(x); a.set_xticklabels(["소","중","대"]); a.set_title(tt,loc="left"); a.spines[["top","right"]].set_visible(False); a.grid(axis="y",color="#e5e4df")
ax[0].legend(frameon=False,fontsize=8,ncol=2); fig.tight_layout(); fig.savefig(FIG/"xgb_all_by_size.png",dpi=130)
