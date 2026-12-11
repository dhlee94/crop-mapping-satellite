"""10) dfilt(셀 단위 Δ분포 제외) vs 기존 기법: 7,383필지 XGBoost 5-fold x 3. t8 과 같은 분할·하이퍼파라미터. 비교 대상 mean/weighted/weighted_50 도 재계산."""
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
ROOT=Path(__file__).resolve().parents[1]; O=PATHS.exp_results("timeseries_validation") / "output"
meta=pd.read_csv(O/"all_meta.csv",encoding="utf-8-sig"); A=np.load(O/"all_ts.npz"); B=np.load(O/"all_ts_dfilt.npz")
feats={m:A[m] for m in ("mean","weighted","weighted_50")}; feats.update({m:B[m] for m in B.files})
meta["size"]=pd.qcut(meta.area_m2,3,labels=["소","중","대"])
sel=meta[meta.CLSF_NM.isin(["논","밭"])].index.to_numpy(); yb=(meta.loc[sel,"CLSF_NM"]=="밭").astype(int).to_numpy()
classes=sorted(meta.CLSF_NM.unique()); ym=meta.CLSF_NM.map({c:i for i,c in enumerate(classes)}).to_numpy()
def xgb(multi): return XGBClassifier(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,n_jobs=6,verbosity=0,random_state=0,eval_metric="mlogloss" if multi else "logloss")
def run(Xall,idx,y,multi,repeats=3):
    X=Xall[idx]; sc=[]; oof=None
    for rep in range(repeats):
        o=np.zeros((len(y),len(classes))) if multi else np.zeros(len(y))
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=rep).split(X,y):
            m=xgb(multi)
            if multi: m.fit(X[tr],y[tr],sample_weight=compute_sample_weight("balanced",y[tr])); p=m.predict_proba(X[te]); o[te]=p; sc.append(dict(f1=f1_score(y[te],p.argmax(1),average="macro"),acc=accuracy_score(y[te],p.argmax(1))))
            else: m.set_params(scale_pos_weight=(y[tr]==0).sum()/(y[tr]==1).sum()); m.fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]; o[te]=p; sc.append(dict(auc=roc_auc_score(y[te],p),ap=average_precision_score(y[te],p)))
        if rep==0: oof=o
    return pd.DataFrame(sc),oof
RB={};RM={};OB={};OM={}
for k,Xa in feats.items(): RB[k],OB[k]=run(Xa,sel,yb,False); RM[k],OM[k]=run(Xa,np.arange(len(meta)),ym,True); print(k,flush=True)
R=pd.DataFrame([dict(model=k,auc=RB[k].auc.mean(),ap=RB[k].ap.mean(),f1_macro=RM[k].f1.mean(),f1_sd=RM[k].f1.std(),acc=RM[k].acc.mean()) for k in feats]); R.to_csv(O/"xgb_dfilt_summary.csv",index=False,encoding="utf-8-sig")
pd.set_option("display.width",200); print(R.round(4).to_string(index=False))
rng=np.random.default_rng(0); n=len(ym); idx=[rng.integers(0,n,n) for _ in range(500)]; pred={k:OM[k].argmax(1) for k in feats}
f=lambda p,i: f1_score(ym[i],p[i],average="macro")
for ref in ("mean","weighted_50"):
    base=np.array([f(pred[ref],i) for i in idx]); print(f"\n6종 macro-F1 차이 vs {ref} (필지 부트스트랩 95% CI):")
    for k in feats:
        if k==ref: continue
        d=np.array([f(pred[k],i) for i in idx])-base; print(f"  {k:12s} {d.mean():+.4f} [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]")
print("\n크기별 macro-F1 (repeat0 OOF):")
S={k:{s:f1_score(ym[(meta['size']==s).to_numpy()],pred[k][(meta['size']==s).to_numpy()],average="macro") for s in ["소","중","대"]} for k in feats}; print(pd.DataFrame(S).T.round(4).to_string())
