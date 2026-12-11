"""6) XGBoost 5-fold: 대표값 추출 기법별 시계열 특징으로 FarmMap 논/밭 분류 성능 비교.
특징: 센서(S2 또는 PS)의 14개 S2 날짜 NDVI 값(결측은 NaN 그대로). 기법 7종 x 센서 2종 + 면적만 베이스라인.
CV: 층화 5-fold x 10회 반복(같은 분할을 모든 기법에 사용 -> 짝지은 비교). 지표: ROC-AUC, PR-AUC(밭=양성).
라벨: FarmMap 2026 CLSF_NM (클립과 IoU>=0.5 매칭된 195필지 중 논 170 / 밭 21, 과수·인삼 제외)"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import json, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
ROOT=Path(__file__).resolve().parents[1]; O=PATHS.exp_results("timeseries_validation") / "output"
METHODS=["mean","median","trimmed","weighted","weighted_50","fixed50","simfix"]
feats=json.load(open(PATHS.FARMMAP_RAW/"farmmap2026_anseong_seoun.geojson",encoding="utf8"))["features"]; cls={str(f["properties"]["ID"]):f["properties"]["CLSF_NM"] for f in feats}
F=pd.read_csv(ROOT/"data"/"fields_204.csv",dtype={"fid":str}); F["cls"]=F.fid.map(cls); F=F[(F.iou>=0.5)&F.cls.isin(["논","밭"])].drop_duplicates("fid").reset_index(drop=True)
y=(F.cls=="밭").astype(int).to_numpy(); print("필지",len(F),"논",(y==0).sum(),"밭",(y==1).sum())
J=pd.read_csv(O/"ps_s2_pairs.csv",parse_dates=["s2_date"],dtype={"fid":str})
def wide(col,m):
    d=J[J.method==m].pivot_table(index="key",columns="s2_date",values=col); return d.reindex(F.key)
rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=0); splits=list(rskf.split(np.zeros(len(y)),y))
def evaluate(X):
    auc=[];ap=[]
    for tr,te in splits:
        pos=y[tr].sum(); m=XGBClassifier(n_estimators=200,max_depth=3,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,min_child_weight=1,scale_pos_weight=(len(tr)-pos)/pos,eval_metric="logloss",random_state=0,n_jobs=4,verbosity=0)
        m.fit(X[tr],y[tr]); p=m.predict_proba(X[te])[:,1]; auc.append(roc_auc_score(y[te],p)); ap.append(average_precision_score(y[te],p))
    return np.array(auc),np.array(ap)
res={}
res["면적만(베이스라인)"]=evaluate(F[["area_m2"]].to_numpy())
for sensor,col in (("S2","s2"),("PS","ps")):
    for m in METHODS: res[f"{sensor} {m}"]=evaluate(wide(col,m).to_numpy())
    print(sensor,"완료",flush=True)
rows=[]
for k,(a,p) in res.items(): rows.append(dict(model=k,auc=a.mean(),auc_sd_fold=a.std(),ap=p.mean(),ap_sd_fold=p.std()))
R=pd.DataFrame(rows); R.to_csv(O/"xgb_cv_summary.csv",index=False,encoding="utf-8-sig"); pd.set_option("display.width",200); print(R.round(3).to_string(index=False))
# 짝지은 비교 (같은 fold 에서의 차이), 반복 단위로 평균 -> 부트스트랩
def paired(a,b,metric):
    da=(res[a][metric]-res[b][metric]).reshape(10,5).mean(axis=1); rng=np.random.default_rng(0); bs=[rng.choice(da,10).mean() for _ in range(4000)]
    return da.mean(),np.percentile(bs,2.5),np.percentile(bs,97.5),(da>0).sum()
print("\n짝지은 차이 (ROC-AUC, 10회 반복 평균):")
for s in ("S2","PS"):
    for m in ("median","weighted","weighted_50","simfix"): 
        d=paired(f"{s} {m}",f"{s} mean",0); print(f"{s} {m} - {s} mean: {d[0]:+.4f}  CI[{d[1]:+.4f},{d[2]:+.4f}]  ({d[3]}/10회 우세)")
pd.DataFrame({k:v[0] for k,v in res.items()}).to_csv(O/"xgb_cv_auc_folds.csv",index=False)
