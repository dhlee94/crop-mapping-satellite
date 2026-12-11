"""검증 fold(OOF, repeat 0) 예측으로 작물별 정답 수·혼동행렬. 산출: output/confusion_*.csv, figures/confusion_best.png"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
ROOT=Path(__file__).resolve().parents[1]; O=PATHS.exp_results("crop5_stats")/"output"; FIG=PATHS.exp_results("crop5_stats")/"figures"; CROPS=["벼","콩","배추","양파","마늘"]
Z=np.load(O/"oof.npz"); y=Z["y"]; keys=[k for k in Z.files if k!="y"]
rows=[]
for k in keys:
    p=Z[k].argmax(1); cm=confusion_matrix(y,p,labels=range(5))
    for i,c in enumerate(CROPS): rows.append(dict(model=k,crop=c,n=int(cm[i].sum()),correct=int(cm[i,i]),recall=cm[i,i]/cm[i].sum(),precision=cm[i,i]/max(cm[:,i].sum(),1),predicted=int(cm[:,i].sum())))
    rows.append(dict(model=k,crop="전체",n=len(y),correct=int((p==y).sum()),recall=(p==y).mean(),precision=np.nan,predicted=len(y)))
R=pd.DataFrame(rows); R.to_csv(O/"confusion_summary.csv",index=False,encoding="utf-8-sig"); pd.set_option("display.width",200)
for k in ("mean","median+std+p25+p75"):
    print(f"\n== {k}"); print(R[R.model==k][["crop","n","correct","recall","precision","predicted"]].round(3).to_string(index=False))
    cm=confusion_matrix(y,Z[k].argmax(1),labels=range(5)); df=pd.DataFrame(cm,index=[f"실제 {c}" for c in CROPS],columns=[f"예측 {c}" for c in CROPS]); print(df.to_string()); df.to_csv(O/f"confusion_{k.replace('+','_')}.csv",encoding="utf-8-sig")
best="median+std+p25+p75"; cm=confusion_matrix(y,Z[best].argmax(1),labels=range(5)); pr=cm/cm.sum(1,keepdims=True)
fig,ax=plt.subplots(1,2,figsize=(13,5.2))
for a,k in zip(ax,("mean",best)):
    c=confusion_matrix(y,Z[k].argmax(1),labels=range(5)); r=c/c.sum(1,keepdims=True); a.imshow(r,cmap="Blues",vmin=0,vmax=1)
    for i in range(5):
        for j in range(5): a.text(j,i,f"{c[i,j]}\n({r[i,j]*100:.0f}%)",ha="center",va="center",fontsize=9,color="white" if r[i,j]>0.55 else "#0b0b0b")
    a.set_xticks(range(5)); a.set_xticklabels(CROPS); a.set_yticks(range(5)); a.set_yticklabels(CROPS); a.set_xlabel("예측"); a.set_ylabel("실제"); a.set_title(f"{k} (정확도 {(Z[k].argmax(1)==y).mean()*100:.1f}%)",loc="left",fontsize=10)
fig.tight_layout(); fig.savefig(FIG/"confusion_mean_vs_best.png",dpi=130)
