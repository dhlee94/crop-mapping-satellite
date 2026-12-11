"""7~10월 자료만 사용한 논/밭 분류 (XGBoost + LLM, 같은 100개)."""
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
import prep_xgb as P, llm_paddy as L
meta, s = P.load()
s = s[s.date >= "2026-07-01"].copy()
test = pd.read_csv(P.OUT/"test100.csv", encoding="utf-8-sig"); tk = list(test.key)
avail = set(s.key.unique())
train = [k for k in meta.index if k not in set(tk) and k in avail]
X = P.features(s, train+tk); y = (meta.loc[train+tk,"label_2026"]=="논").astype(int).values
Xtr,ytr,Xte,yte = X.iloc[:len(train)],y[:len(train)],X.iloc[len(train):],y[len(train):]
m = xgb.XGBClassifier(n_estimators=300,max_depth=5,learning_rate=0.05,subsample=0.8,colsample_bytree=0.8,n_jobs=4,random_state=0).fit(Xtr,ytr)
pr = (m.predict_proba(Xte)[:,1]>0.5).astype(int)
print("XGB(7~10월) 100개", (pr==yte).mean(), "논", (pr[yte==1]==1).mean(), "밭", (pr[yte==0]==0).mean(), "| 학습필지 수", len(train))
cv = cross_val_score(m,Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=0),scoring="accuracy")
print("5-fold CV", cv.mean().round(4))
print(pd.Series(m.feature_importances_,index=X.columns).sort_values(ascending=False).head(6).round(3).to_string())
L.SYSTEM = ("당신은 Sentinel-2 시계열로 필지가 논(벼 등 담수 재배)인지 밭인지 판별하는 원격탐사 전문가입니다. "
            "관측은 7~10월(모내기·물대기 이후)뿐이라 담수 신호는 없습니다. 벼는 7~9월에 생육 정점과 10월 수확 후 하락, "
            "밭작물은 작물에 따라 정점 시기·형태·수확 시기가 다양합니다. 시계열만 근거로 판단하고, 확신이 낮으면 confidence 를 낮게 주세요.")
an = L.LLMPhenologyAnalyzer(provider="anthropic", model="claude-haiku-5-5", max_tokens=4096)
rows=[]
for k, lab in zip(test.key, test.label):
    try:
        r = an.call(L.prompt(s,k), L.Out, L.SYSTEM); rows.append(dict(key=k,label=lab,llm_pred=r.answer,llm_conf=r.confidence,reason=r.reason))
    except Exception as e:
        rows.append(dict(key=k,label=lab,llm_pred=None,reason=str(e)[:80]))
d = pd.DataFrame(rows); d["xgb_pred"]=np.where(pr==1,"논","밭")
d.to_csv(P.OUT/"julOct_test100.csv",index=False,encoding="utf-8-sig")
print("LLM 실패", d.llm_pred.isna().sum())
a=d[d.llm_pred.notna()]; Lk=a.llm_pred==a.label; Xk=a.xgb_pred==a.label
print("LLM(7~10월)", Lk.mean(), "논", Lk[a.label=="논"].mean(), "밭", Lk[a.label=="밭"].mean())
print(pd.crosstab(Lk,Xk,rownames=["LLM맞음"],colnames=["XGB맞음"]))
a=a.assign(cb=pd.cut(a.llm_conf,[0,60,75,100]),L=Lk); print(a.groupby("cb",observed=True).L.agg(["mean","size"]))
print(an.usage_summary())
