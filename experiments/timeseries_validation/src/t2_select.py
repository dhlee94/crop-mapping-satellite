"""2) 204필지(면적 3분위 68씩) 선정 + S2 맑은 날짜(구름<20%) ±1일 PS clear 촬영 목록. 다운로드 없음.
필지 선정: 206필지 중 소/중/대 각 68. 중(70)에서 2개 제외(SkySat 60필지에 속하지 않는 것 우선, 고정 시드)."""
import sys, json, urllib.request
from pathlib import Path
import numpy as np, pandas as pd
from shapely import wkt
from shapely.geometry import shape
from shapely.strtree import STRtree
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"data"
sys.path.insert(0, str(ROOT.parents[0]/"skysat_grid_analysis"/"src")); import config as C
caps=pd.read_csv(D/"ps_caps_meta.csv"); caps["acq"]=pd.to_datetime(caps.acq)
f=pd.read_csv(D/"ps_fields_meta.csv")
# FarmMap 폴리곤 매칭
feats=json.load(open(C.AOIS["anseong_seoun"][1],encoding="utf8"))["features"]
geoms=[shape(x["geometry"]) for x in feats]; ids=[str(x["properties"]["ID"]) for x in feats]; tree=STRtree(geoms)
first=caps.drop_duplicates("key").set_index("key").b
fid=[];iou=[]
for k in f.key:
    bg=wkt.loads(first[k]); best=(None,0)
    for i in tree.query(bg):
        v=bg.intersection(geoms[i]).area/bg.union(geoms[i]).area
        if v>best[1]: best=(ids[i],v)
    fid.append(best[0]); iou.append(best[1])
f["fid"]=fid; f["iou"]=iou
sky=set(pd.read_csv(C.ROOT/"data"/"selection.csv",encoding="utf-8-sig",dtype={"fid":str}).fid); f["in_sky60"]=f.fid.isin(sky)
print("FarmMap 매칭 IoU>=0.5:",(f.iou>=0.5).sum(),"/",len(f),"| 중복 fid:",f.fid.duplicated().sum(),"| SkySat60 포함:",f.in_sky60.sum())
q1,q2=f.area_m2.quantile([1/3,2/3]); f["size"]=np.where(f.area_m2<q1,"소",np.where(f.area_m2<q2,"중","대"))
print("3분위 경계:",round(q1),round(q2),f["size"].value_counts().to_dict())
rng=np.random.default_rng(0); drop=[]
for s,n in f["size"].value_counts().items():
    extra=n-68
    if extra>0:
        cand=f[(f["size"]==s)&(~f.in_sky60)].index.to_numpy(); drop+=list(rng.choice(cand,extra,replace=False))
sel=f.drop(index=drop); print("최종",len(sel),sel["size"].value_counts().to_dict(),"| SkySat60 포함",sel.in_sky60.sum())
sel.to_csv(D/"fields_204.csv",index=False)
# S2 날짜 (구름<20%)
def post(u,x): return json.load(urllib.request.urlopen(urllib.request.Request(u,data=json.dumps(x).encode(),headers={"Content-Type":"application/json"}),timeout=90))
fs=post("https://planetarycomputer.microsoft.com/api/stac/v1/search",{"collections":["sentinel-2-l2a"],"bbox":[127.208,36.918,127.275,36.972],"datetime":"2026-04-01T00:00:00Z/2026-10-31T23:59:59Z","limit":200})["features"]
s2=pd.DataFrame([dict(scene=x["id"],date=pd.Timestamp(x["properties"]["datetime"][:10]),tile=x["properties"]["s2:mgrs_tile"],cloud=round(x["properties"]["eo:cloud_cover"],1),baseline=x["properties"].get("s2:processing_baseline")) for x in fs])
s2=s2[s2.cloud<20].sort_values(["date","tile"]); s2.to_csv(D/"s2_scenes.csv",index=False)
dates=sorted(s2.date.unique()); print("S2 맑은 장면",len(s2),"날짜",len(dates))
# PS: S2 날짜 ±1일, clear==1, 선정 필지
c=caps[(caps.clear==1)&caps.key.isin(sel.key)].copy(); c["day"]=c.acq.dt.normalize()
rows=[]
for d0 in dates:
    m=c[(c.day>=d0-pd.Timedelta(days=1))&(c.day<=d0+pd.Timedelta(days=1))].copy(); m["s2_date"]=d0; m["dd"]=(m.day-d0).dt.days; rows.append(m)
p=pd.concat(rows)
# 같은 촬영이 두 S2 날짜에 걸치면 가까운 쪽 하나만
p=p.sort_values("dd",key=abs).drop_duplicates("id")
p=p.merge(sel[["key","fid","size"]],on="key"); p.to_csv(D/"ps_download_plan.csv",index=False)
print("\nPS 다운로드 후보 촬영:",len(p),"(필지당 중앙값",int(p.groupby("key").size().median()),", 최소",int(p.groupby("key").size().min()),")")
print(p.groupby("s2_date").agg(촬영=("id","count"),필지=("key","nunique")).assign(dd0=p[p.dd==0].groupby("s2_date").size()).to_string())
print("날짜차 분포:",p.dd.value_counts().sort_index().to_dict()); print("크기별 촬영:",p.groupby("size").size().to_dict())
