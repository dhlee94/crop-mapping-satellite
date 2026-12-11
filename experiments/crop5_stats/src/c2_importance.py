"""작물별 중요 특징: 특징=[ndvi(평균), ndvi_std, ndvi_p25, ndvi_p75, ndre(20m)] x 2주 구간 29개 = 145개.
5-fold 검증 fold 에서 XGBoost SHAP 기여도(pred_contribs, 클래스별)의 |평균|을 모아 작물별 중요도로 사용 (표본 밖 기준).
산출: output/importance_by_crop.csv, output/importance_top10.csv, figures/importance_heatmap.png"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
ROOT=Path(__file__).resolve().parents[1]; O=PATHS.exp_results("crop5_stats")/"output"; FIG=PATHS.exp_results("crop5_stats")/"figures"
src=open(ROOT/"src"/"c1_xgb_stats.py",encoding="utf8").read(); ns={"__file__":str(ROOT/"src"/"c1_xgb_stats.py")}
exec(src[:src.index("SETS=")],ns)   # 데이터 구성 부분만 재사용 (meta, y, FE, CROPS, t0, NB)
meta,y,FE,CROPS,t0,NB=ns["meta"],ns["y"],ns["FE"],ns["CROPS"],ns["t0"],ns["NB"]
TYPES=[("ndvi","NDVI 평균"),("ndvi_std","NDVI 표준편차"),("ndvi_p25","NDVI p25"),("ndvi_p75","NDVI p75"),("ndre","NDRE(20m)")]
X=np.hstack([FE[k] for k,_ in TYPES]); names=[(lab,b) for k,lab in TYPES for b in range(NB)]
def binlab(b): d=t0+pd.Timedelta(days=14*b); return f"{d.month}월{'상' if d.day<=10 else '중' if d.day<=20 else '하'}"
sh=np.zeros((len(y),len(CROPS),X.shape[1]))
for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
    m=xgb.XGBClassifier(n_estimators=250,max_depth=4,learning_rate=0.06,subsample=0.8,colsample_bytree=0.8,n_jobs=6,verbosity=0,random_state=0,eval_metric="mlogloss")
    m.fit(X[tr],y[tr],sample_weight=compute_sample_weight("balanced",y[tr]))
    c=m.get_booster().predict(xgb.DMatrix(X[te]),pred_contribs=True); sh[te]=c[:,:,:-1]
rows=[]
for ci,crop in enumerate(CROPS):
    mine=(y==ci); imp=np.abs(sh[:,ci,:]); tot=imp.mean(axis=0)   # 모든 필지에서 그 작물 클래스 점수에 기여한 크기
    for j,(lab,b) in enumerate(names): rows.append(dict(crop=crop,type=lab,bin=b,period=f"{(t0+pd.Timedelta(days=14*b)).strftime('%Y-%m-%d')}",label=binlab(b),imp=tot[j],imp_in_crop=imp[mine,j].mean()))
D=pd.DataFrame(rows); D["share"]=D.groupby("crop").imp.transform(lambda s:s/s.sum()); D.to_csv(O/"importance_by_crop.csv",index=False,encoding="utf-8-sig")
top=D.sort_values(["crop","imp"],ascending=[True,False]).groupby("crop").head(10); top.to_csv(O/"importance_top10.csv",index=False,encoding="utf-8-sig")
pd.set_option("display.width",200)
for c in CROPS:
    t=top[top.crop==c]; print(f"\n== {c}  (n={int((y==CROPS.index(c)).sum())})"); print("  ".join(f"{r.type}@{r.period[:7]}{r.label[-1]}({r.share*100:.1f}%)" for r in t.itertuples()))
print("\n특징 종류별 중요도 비중(%):"); print((D.groupby(["crop","type"]).share.sum().unstack()[[l for _,l in TYPES]]*100).round(1).reindex(CROPS).to_string())
D["month"]=pd.to_datetime(D.period).dt.to_period("M").astype(str); print("\n월별 중요도 비중(%, 상위 3개월):")
for c in CROPS: m=D[D.crop==c].groupby("month").share.sum().sort_values(ascending=False).head(4); print(" ",c,{k:round(v*100,1) for k,v in m.items()})
# 그림: 작물별 [특징종류 x 2주구간] 히트맵
fig,axes=plt.subplots(5,1,figsize=(15,11),sharex=True)
for ax,c in zip(axes,CROPS):
    M=D[D.crop==c].pivot(index="type",columns="bin",values="share").reindex([l for _,l in TYPES])*100
    im=ax.imshow(M.to_numpy(),aspect="auto",cmap="Blues",vmin=0,vmax=max(3,np.nanpercentile(M.to_numpy(),99))); ax.set_yticks(range(len(TYPES))); ax.set_yticklabels(M.index,fontsize=8); ax.set_title(f"{c} — 특징 중요도 비중(%)",loc="left",fontsize=10)
    for s in ax.spines.values(): s.set_visible(False)
axes[-1].set_xticks(range(0,NB,2)); axes[-1].set_xticklabels([(t0+pd.Timedelta(days=14*b)).strftime("%y-%m") for b in range(0,NB,2)],rotation=45,fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"importance_heatmap.png",dpi=130)
