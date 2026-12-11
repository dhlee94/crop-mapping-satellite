"""5작물(벼·콩·배추·양파·마늘) 분류: 기존 S2 필지 통계(data/interim/sentinel2/data_stats/all_stats_{10,20,60}m.csv)로 XGBoost 5-fold.
특징: 2주 간격 bin(2025-10-01~2026-10-31, 29개)의 NDVI, 필지 안 선형보간(관측 가용 패턴이 지역을 누설하는 것을 줄이기 위함).
비교: 해상도 10/20/60m x 특징구성 {mean(ndvi), median(ndvi_median), mean+std, mean+std+p25+p75, median+std+p25+p75}
CV: 층화 5-fold x 3회. 지표 macro-F1, accuracy. OOF(repeat0)로 필지 단위 부트스트랩 CI, 크기별/작물별 분해."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, warnings, time; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
ROOT=Path(__file__).resolve().parents[1]; O=PATHS.exp_results("crop5_stats")/"output"; S=PATHS.S2_DATA_STATS
COLS=["field_id","region","crop","date","valid_frac","area_px","ndvi","ndvi_median","ndvi_std","ndvi_p25","ndvi_p75"]
t0=pd.Timestamp("2025-10-01"); NB=29
def pivot(d,c):
    w=d.pivot_table(index="field_id",columns="bin",values=c,aggfunc="mean").reindex(columns=range(NB)); return w
def build10():
    d=pd.read_csv(S/"all_stats_10m.csv",usecols=COLS); d["date"]=pd.to_datetime(d.date); d=d[d.valid_frac>=0.8].copy(); d["bin"]=((d.date-t0).dt.days//14).clip(0,NB-1)
    fields=d.drop_duplicates("field_id")[["field_id","region","crop"]].reset_index(drop=True); out={}
    for c in ["ndvi","ndvi_median","ndvi_std","ndvi_p25","ndvi_p75"]: out[c]=pivot(d,c).reindex(fields.field_id).interpolate(axis=1,limit_direction="both")
    ap=d.drop_duplicates("field_id").set_index("field_id").area_px.reindex(fields.field_id).to_numpy()
    return fields,out,ap
def build20():
    d=pd.read_csv(S/"all_stats_20m.csv",usecols=["field_id","date","valid_frac","B05","B05_median","B8A","B8A_median"]); d["date"]=pd.to_datetime(d.date); d=d[d.valid_frac>=0.8].copy(); d["bin"]=((d.date-t0).dt.days//14).clip(0,NB-1)
    d["ndre"]=(d.B8A-d.B05)/(d.B8A+d.B05); d["ndre_median"]=(d.B8A_median-d.B05_median)/(d.B8A_median+d.B05_median)
    return {c:pivot(d,c).interpolate(axis=1,limit_direction="both") for c in ["ndre","ndre_median"]}
fields,out10,ap_all=build10(); o20=build20(); print("10m 필지",len(fields),"| 20m 레드에지 필지",len(o20["ndre"]),flush=True)
ok=fields.field_id.isin(o20["ndre"].index).to_numpy()&np.isfinite(out10["ndvi"].to_numpy()).all(axis=1); print("10m+20m 공통(보간 후 결측 없음) 필지:",ok.sum())
meta=fields[ok].reset_index(drop=True); ap=ap_all[ok]
FE={k:v.reindex(meta.field_id).to_numpy(np.float32) for k,v in out10.items()}; FE.update({k:v.reindex(meta.field_id).to_numpy(np.float32) for k,v in o20.items()})
for k in list(FE): FE[k]=np.nan_to_num(FE[k],nan=np.nan)
CROPS=["벼","콩","배추","양파","마늘"]
y=meta.crop.map({c:i for i,c in enumerate(CROPS)}).to_numpy(); print(meta.crop.value_counts().to_dict(),"| 지역수",meta.region.nunique(),flush=True)
SETS={"mean":["ndvi"],"median":["ndvi_median"],"mean+std":["ndvi","ndvi_std"],"mean+std+p25+p75":["ndvi","ndvi_std","ndvi_p25","ndvi_p75"],"median+std+p25+p75":["ndvi_median","ndvi_std","ndvi_p25","ndvi_p75"],"mean+NDRE20m(mean)":["ndvi","ndre"],"median+NDRE20m(median)":["ndvi_median","ndre_median"]}
def feat(names): return np.hstack([FE[n] for n in names])
def run(X,rep=3):
    sc=[]; oof=None
    for r in range(rep):
        o=np.zeros((len(y),len(CROPS)))
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=r).split(X,y):
            m=XGBClassifier(n_estimators=250,max_depth=4,learning_rate=0.06,subsample=0.8,colsample_bytree=0.8,n_jobs=6,verbosity=0,random_state=0,eval_metric="mlogloss")
            m.fit(X[tr],y[tr],sample_weight=compute_sample_weight("balanced",y[tr])); p=m.predict_proba(X[te]); o[te]=p
            sc.append(dict(f1=f1_score(y[te],p.argmax(1),average="macro"),acc=accuracy_score(y[te],p.argmax(1))))
        if r==0: oof=o
    return pd.DataFrame(sc),oof
R={};OO={}; t=time.time()
for k,names in SETS.items(): R[k],OO[k]=run(feat(names)); print(k,f"{time.time()-t:.0f}s",flush=True)
T=pd.DataFrame([dict(feat=k,f1=v.f1.mean(),f1_sd=v.f1.std(),acc=v.acc.mean()) for k,v in R.items()]); T.to_csv(O/"summary.csv",index=False,encoding="utf-8-sig"); pd.set_option("display.width",200); print(T.round(4).to_string(index=False))
rng=np.random.default_rng(0); n=len(y); idx=[rng.integers(0,n,n) for _ in range(500)]; pred={k:v.argmax(1) for k,v in OO.items()}; fn=lambda p,i: f1_score(y[i],p[i],average="macro")
def cmp(a,b):
    d=np.array([fn(pred[a],i)-fn(pred[b],i) for i in idx]); return f"{a} - {b}: {d.mean():+.4f} [{np.percentile(d,2.5):+.4f},{np.percentile(d,97.5):+.4f}]"
print("== 대표값"); print(" ",cmp("median","mean"))
print("== 내부 통계 추가"); [print(" ",cmp(a,b)) for a,b in (("mean+std","mean"),("mean+std+p25+p75","mean"),("median+std+p25+p75","median"))]
print("== 20m 레드에지 추가"); [print(" ",cmp(a,b)) for a,b in (("mean+NDRE20m(mean)","mean"),("median+NDRE20m(median)","median"))]
sz=pd.qcut(ap,3,labels=["소","중","대"]); print("10m 면적(픽셀) 3분위 경계:",np.quantile(ap,[1/3,2/3]).round(1))
rows=[dict(model=k,size=s,f1=f1_score(y[(sz==s)],pred[k][(sz==s)],average="macro")) for k in SETS for s in ["소","중","대"]]; print(pd.DataFrame(rows).pivot(index="model",columns="size",values="f1")[["소","중","대"]].reindex(list(SETS)).round(4).to_string())
print("작물별 F1:"); print(pd.DataFrame({k:dict(zip(CROPS,f1_score(y,v,average=None,labels=range(5)).round(3))) for k,v in pred.items()}).T.to_string())
np.savez_compressed(O/"oof.npz",y=y,**{k:v for k,v in OO.items()})
