"""논/밭 분류: 2026 S2(5~10월, 1~4월 자료 미사용). 평가 100개 추출 + 반월 지수 특징 + XGBoost.
정답은 meta 의 label_2026 만 사용. stats 의 crop/year_season 열은 쓰지 않는다."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import numpy as np, pandas as pd
from pathlib import Path
FM = PATHS.FARMMAP_WORK
OUT = PATHS.LLM_PADDY_DIR; OUT.mkdir(exist_ok=True)
AOIS = ["aoi_haenam_sani_2026", "aoi_anseong_seoun_2026"]

def load():
    meta = pd.read_csv(FM/"farmmap_fields_meta.csv", encoding="utf-8-sig", dtype={"field_id": str})
    meta = meta[meta.label_changed == 0]            # 연도 간 라벨이 바뀐 필지는 제외
    parts = []
    for a in AOIS:
        d = pd.read_csv(FM/"stats"/a/f"{a}_stats_10m.csv", encoding="utf-8-sig", dtype={"field_id": str},
                        usecols=["scene_id","date","field_id","region","valid_frac","B03","B04","B08"])
        d = d[d.valid_frac >= 0.9]
        e = pd.read_csv(FM/"stats"/a/f"{a}_stats_20m.csv", encoding="utf-8-sig", dtype={"field_id": str},
                        usecols=["scene_id","field_id","B05","B8A","B11","B12"])
        parts.append(d.merge(e, on=["scene_id","field_id"], how="left"))
    s = pd.concat(parts)
    s = s[s.set_index(["region","field_id"]).index.isin(meta.set_index(["region","field_id"]).index)]
    s["date"] = pd.to_datetime(s["date"])
    f = lambda a,b: (a-b)/(a+b)
    s["ndvi"]=f(s.B08,s.B04); s["ndre"]=f(s.B8A,s.B05); s["ndmi"]=f(s.B08,s.B11); s["mndwi"]=f(s.B03,s.B11)
    s["nbr"]=f(s.B08,s.B12)
    s["key"]=s.region+":"+s.field_id
    meta["key"]=meta.region+":"+meta.field_id
    return meta.set_index("key"), s

def features(s, keys):
    s = s.copy(); s["bin"]=s.date.dt.strftime("%m")+np.where(s.date.dt.day<=15,"a","b")
    vars_=["ndvi","ndre","ndmi","mndwi","nbr","B08","B11"]
    w = s.groupby(["key","bin"])[vars_].median().unstack("bin")
    w.columns=[f"{v}_{b}" for v,b in w.columns]
    w = w.reindex(keys)
    ag = s.groupby("key")
    for v in ["ndvi","ndmi","mndwi"]:
        w[f"{v}_max"]=ag[v].max().reindex(keys); w[f"{v}_min"]=ag[v].min().reindex(keys)
    w["n_obs"]=ag.size().reindex(keys)
    w["anseong"]=[int(k.startswith("안성")) for k in keys]
    return w

if __name__=="__main__":
    import xgboost as xgb
    meta, s = load()
    rng = np.random.RandomState(0)
    test=[]
    for lab in ["논","밭"]:
        ks = meta.index[(meta.label_2026==lab)&meta.index.isin(s.key.unique())]
        test += list(rng.choice(ks, 50, replace=False))
    train=[k for k in meta.index if k not in set(test) and k in set(s.key.unique())]
    pd.DataFrame({"key":test,"label":meta.loc[test,"label_2026"].values}).to_csv(OUT/"test100.csv",index=False,encoding="utf-8-sig")
    X=features(s, train+test); y=(meta.loc[train+test,"label_2026"]=="논").astype(int).values
    Xtr,ytr,Xte,yte=X.iloc[:len(train)],y[:len(train)],X.iloc[len(train):],y[len(train):]
    print("train",len(train),"논",ytr.sum(),"| test",len(test),"논",yte.sum(),"| 특징",X.shape[1])
    m=xgb.XGBClassifier(n_estimators=300,max_depth=5,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,n_jobs=4,random_state=0)
    m.fit(Xtr,ytr); p=m.predict_proba(Xte)[:,1]; pred=(p>0.5).astype(int)
    print("XGB 100개 정확도",(pred==yte).mean(), "논 정확도",(pred[yte==1]==1).mean(),"밭 정확도",(pred[yte==0]==0).mean())
    pd.DataFrame({"key":test,"label":np.where(yte==1,"논","밭"),"xgb_p_paddy":p,"xgb_pred":np.where(pred==1,"논","밭")}).to_csv(OUT/"xgb_test100.csv",index=False,encoding="utf-8-sig")
    # 보조: 학습 밖 필지 5-fold CV (비용 0)
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    cv=cross_val_score(m,Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=0),scoring="accuracy",n_jobs=1)
    print("학습 필지 5-fold CV 정확도",cv.round(4),cv.mean().round(4))
    imp=pd.Series(m.feature_importances_,index=X.columns).sort_values(ascending=False).head(10); print(imp.round(3))
