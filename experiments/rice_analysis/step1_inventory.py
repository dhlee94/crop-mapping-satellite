"""논(벼) 1단계: 데이터 점검 - 지역별 필지 수, 관측 수, 기간 커버리지, 25/26 비교 가능 구간."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys; sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd, glob, os
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200)
OUT=str(PATHS.RICE_OUT)
# --- Sentinel-2 (10m)
s=pd.concat([pd.read_csv(f,usecols=['date','field_id','region','ndvi','valid_frac','cloud_cover'])
             for f in sorted(glob.glob(str(PATHS.S2_DATA_STATS / '*_벼' / '*stats_10m.csv')))])
s['date']=pd.to_datetime(s.date); s['region']=s.region.str.replace(' ','_')
# --- Fusion (PlanetScope 융합)
t=pd.read_csv(PATHS.FUSION_OUTPUT / 'regions_벼' / 'timeseries_long.csv',usecols=['field_id','date','index','value','clear','region'])
t['date']=pd.to_datetime(t.date); n=t[t['index']=='ndvi'].copy()
m=pd.read_csv(PATHS.FUSION_OUTPUT / 'regions_벼' / 'matches.csv')
def period(d):
    y,mo=d.year,d.month
    if mo>=10: return f'{y}_가을(10-12)' if mo<=12 else None
    if 5<=mo<=9: return f'{y}_생육기(5-9)'
    return f'{y}_겨울/봄(1-4)'
for df in (s,n): df['period']=df.date.apply(period)
rows=[]
for r in sorted(s.region.unique()):
    ss=s[s.region==r]; nn=n[n.region==r]; mm=m[m.region==r]
    rows.append(dict(region=r,S2_필지=ss.field_id.nunique(),융합_필지=nn.field_id.nunique(),
        매칭률=round(mm.matched.mean(),3) if len(mm) else None,
        S2_유효비율=round((ss.valid_frac>=0.5).mean(),2),
        S2_26생육기_obs_필지=round(((ss.period=='2026_생육기(5-9)')&(ss.valid_frac>=0.5)).sum()/ss.field_id.nunique(),1),
        융합_26생육기_obs_필지=round((nn.period=='2026_생육기(5-9)').sum()/nn.field_id.nunique(),1),
        융합_25가을_obs_필지=round((nn.period=='2025_가을(10-12)').sum()/nn.field_id.nunique(),1),
        융합_26가을_obs_필지=round((nn.period=='2026_가을(10-12)').sum()/nn.field_id.nunique(),1),
        융합_시작=nn.date.min().date(),융합_끝=nn.date.max().date()))
inv=pd.DataFrame(rows); print(inv.to_string(index=False)); inv.to_csv(f'{OUT}/step1_region_inventory.csv',index=False,encoding='utf-8-sig')
# 월별 커버리지(융합, 지역x월 필지당 관측일수)
n['ym']=n.date.dt.to_period('M')
cov=n.groupby(['region','ym']).apply(lambda g: g.groupby('field_id').date.nunique().mean()).unstack().round(1)
print('\n[융합 NDVI 필지당 관측일수 / 월]'); print(cov.to_string()); cov.to_csv(f'{OUT}/step1_monthly_coverage_fusion.csv',encoding='utf-8-sig')
print('\nmatches 요약:',m.matched.value_counts().to_dict(),'/ IoU<0.9:',(m.iou<0.9).sum(),'/ region_exact_ok False:',(~m.region_exact_ok).sum())
# 이상치 점검
print('\nNDVI 범위(융합):',n.value.describe().round(3).to_dict())
print('필지 중복(융합 field_id 수 vs S2):',n.field_id.nunique(),s.field_id.nunique(), '공통:',len(set(n.field_id.str.split(':').str[1])&set(s.field_id)))
