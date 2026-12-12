"""Exploratory subsystem detector; historical development data only."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parent
def locate(n): return next(p for p in (ROOT/'data'/'raw'/n, ROOT/n) if p.exists())
d=pd.read_csv(locate('telemetry.csv')); d.timestamp_utc=pd.to_datetime(d.timestamp_utc,utc=True); d=d.sort_values('timestamp_utc').drop_duplicates('timestamp_utc').reset_index(drop=True)
d=d[d.timestamp_utc<pd.Timestamp('2026-09-20',tz='UTC')].copy(); d.batt_temp_C=d.batt_temp_C.replace(-999,np.nan)
d['thermal_delta']=d.batt_temp_C-d.panel_temp_C
cols=['batt_voltage_V','batt_current_A','batt_temp_C','soc_pct','solar_array_current_A','panel_temp_C']; seg=d.timestamp_utc.diff().ne(pd.Timedelta(minutes=1)).cumsum()
for c in cols: d[c+'_diff5']=d.groupby(seg)[c].diff(5)
d['phase']=np.where(d.solar_array_current_A>1,'sun','dark')
l=pd.read_csv(locate('labels_train.csv')); l.start_utc=pd.to_datetime(l.start_utc,utc=True); l.end_utc=pd.to_datetime(l.end_utc,utc=True)
fit=d[d.timestamp_utc<pd.Timestamp('2026-09-07',tz='UTC')]; cal=d[d.timestamp_utc.between(pd.Timestamp('2026-09-07',tz='UTC'),pd.Timestamp('2026-09-08 23:59',tz='UTC'))]; v=d[d.timestamp_utc>=pd.Timestamp('2026-09-09',tz='UTC')].copy()
v['label']=False; v['baseline']=False; v['subsystem']=False; v['scored']=False
for _,e in l.iterrows(): v.loc[v.timestamp_utc.between(e.start_utc,e.end_utc),'label']=True
for mode in ['NOMINAL','PAYLOAD']:
 a=fit[fit['mode']==mode]; b=cal[cal['mode']==mode]; idx=v.index[v['mode']==mode]
 if min(len(a),len(b))<20: continue
 f=cols+[c+'_diff5' for c in cols]; m=make_pipeline(SimpleImputer(strategy='median'),IsolationForest(n_estimators=200,random_state=42,n_jobs=-1)); m.fit(a[f]); v.loc[idx,'baseline']=m.decision_function(v.loc[idx,f])<np.quantile(m.decision_function(b[f]),.01); v.loc[idx,'scored']=True
 # Condition robust subsystem deviations on observed solar regime.
 fs=['batt_temp_C','thermal_delta','batt_voltage_V','batt_current_A','soc_pct','batt_voltage_V_diff5','batt_temp_C_diff5']
 def score(x):
  out=pd.Series(np.nan,index=x.index)
  for phase in ['sun','dark']:
   ref=a[a.phase==phase]; ix=x.index[x.phase==phase]
   if len(ref)<20: ref=a
   med=ref[fs].median(); scale=(ref[fs]-med).abs().median()*1.4826; scale=scale.clip(lower=.01)
   out.loc[ix]=((x.loc[ix,fs]-med)/scale).abs().max(axis=1)
  return out
 v.loc[idx,'subsystem']=score(v.loc[idx])>score(b).quantile(.99)
v['hybrid']=v.baseline|v.subsystem
q=v[v.scored]
for method in ['baseline','subsystem','hybrid']:
 print(method, 'precision',round(precision_score(q.label,q[method],zero_division=0),4),'recall',round(recall_score(q.label,q[method]),4),'f1',round(f1_score(q.label,q[method]),4),'unlabelled flag rate',round(q.loc[~q.label,method].mean(),4))
 for _,e in l.iterrows():
  p=q[q.timestamp_utc.between(e.start_utc,e.end_utc)]; h=p[p[method]]; print(e.subsystem,len(h),'/',len(p),'delay', (h.timestamp_utc.min()-e.start_utc).total_seconds()/60 if len(h) else None)
print('Exploratory comparison on previously inspected historical windows; not independent validation or final model accuracy.')
