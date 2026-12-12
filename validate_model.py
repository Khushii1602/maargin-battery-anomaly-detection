"""Historical proxy validation and operational trend review; no test fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'/'results'; OUT.mkdir(parents=True,exist_ok=True)
FIG=ROOT/'outputs'/'figures'; FIG.mkdir(parents=True,exist_ok=True)
def locate(name):
    return next(p for p in [ROOT/'data'/'raw'/name,ROOT/name] if p.exists())
d=pd.read_csv(locate('telemetry.csv')); d.timestamp_utc=pd.to_datetime(d.timestamp_utc,utc=True,errors='coerce'); d=d.dropna(subset=['timestamp_utc']).sort_values('timestamp_utc').drop_duplicates('timestamp_utc').reset_index(drop=True)
d.batt_temp_C=d.batt_temp_C.replace(-999,np.nan)
l=pd.read_csv(locate('labels_train.csv')); l.start_utc=pd.to_datetime(l.start_utc,utc=True); l.end_utc=pd.to_datetime(l.end_utc,utc=True)
cols=['batt_voltage_V','batt_current_A','batt_temp_C','soc_pct','solar_array_current_A','panel_temp_C']
seg=d.timestamp_utc.diff().ne(pd.Timedelta(minutes=1)).cumsum()
for c in cols:
    d[c+'_diff5']=d.groupby(seg)[c].diff(5)
features=cols+[c+'_diff5' for c in cols]
fit=d[d.timestamp_utc<pd.Timestamp('2026-09-07',tz='UTC')]; cal=d[d.timestamp_utc.between(pd.Timestamp('2026-09-07',tz='UTC'),pd.Timestamp('2026-09-08 23:59',tz='UTC'))]
v=d[d.timestamp_utc.between(pd.Timestamp('2026-09-09',tz='UTC'),pd.Timestamp('2026-09-19 23:59',tz='UTC'))].copy()
v['iforest_score']=np.nan; v['zscore_score']=np.nan; v['iforest_flag']=False; v['zscore_flag']=False; v['scored']=False
for mode in ['NOMINAL','PAYLOAD']:
    a=fit[fit['mode']==mode]; b=cal[cal['mode']==mode]; idx=v.index[v['mode']==mode]
    if min(len(a),len(b))<20: continue
    model=make_pipeline(SimpleImputer(strategy='median'),IsolationForest(n_estimators=200,random_state=42,n_jobs=-1)); model.fit(a[features]); threshold=np.quantile(model.decision_function(b[features]),.01)
    v.loc[idx,'iforest_score']=threshold-model.decision_function(v.loc[idx,features]); v.loc[idx,'iforest_flag']=v.loc[idx,'iforest_score']>0
    med=a[cols].median(); mad=(a[cols]-med).abs().median().replace(0,np.nan); scale=1.4826*mad
    z=lambda x: ((x[cols]-med)/scale).abs().max(axis=1)
    v.loc[idx,'zscore_score']=z(v.loc[idx])-z(b).quantile(.99); v.loc[idx,'zscore_flag']=v.loc[idx,'zscore_score']>0; v.loc[idx,'scored']=True
v['labelled']=False; rows=[]
for _,e in l.iterrows():
    mask=v.timestamp_utc.between(e.start_utc,e.end_utc); v.loc[mask,'labelled']=True
    for method in ['iforest_flag','zscore_flag']:
        p=v[mask & v.scored]; hits=p[p[method]]; rows.append(dict(subsystem=e.subsystem,method=method,start_utc=e.start_utc,end_utc=e.end_utc,scored_rows=len(p),flagged_rows=len(hits),event_detected=not hits.empty,delay_min=(hits.timestamp_utc.min()-e.start_utc).total_seconds()/60 if len(hits) else np.nan))
res=pd.DataFrame(rows); res.to_csv(OUT/'historical_validation.csv',index=False)
normal=v[v.scored & ~v.labelled]; summary=pd.DataFrame([dict(method=m,events_detected=int(res.loc[res.method==m,'event_detected'].sum()),events_total=len(l),unlabelled_flag_rate_pct=100*normal[m].mean()) for m in ['iforest_flag','zscore_flag']]); summary.to_csv(OUT/'validation_summary.csv',index=False)
# Compare like operating conditions, avoiding eclipse/sunlight mixing.
t=d[(d.timestamp_utc>=pd.Timestamp('2026-09-23 00:05',tz='UTC')) & (d['mode']=='NOMINAL') & d.eclipse_flag.isin([0,1])].copy(); t['date']=t.timestamp_utc.dt.floor('D'); t['current_band']=np.where(t.batt_current_A>=0,'positive','negative')
trend=t.groupby(['date','eclipse_flag','current_band']).agg(readings=('soc_pct','size'),voltage=('batt_voltage_V','median'),soc=('soc_pct','median'),solar=('solar_array_current_A','median')).reset_index(); trend.to_csv(OUT/'battery_health_by_regime.csv',index=False)
fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True)
for (e,c),g in trend[trend.readings>=30].groupby(['eclipse_flag','current_band']):
    for a,col in zip(ax,['voltage','soc']): a.plot(g.date,g[col],marker='.',label=f'eclipse={e:g}, current={c}'); a.set_ylabel(col); a.legend(fontsize=8); a.grid(alpha=.2)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG/'battery_health_by_regime.png',dpi=160); plt.close(fig)
print(res.to_string(index=False)); print(summary.to_string(index=False)); print('Historical proxy only: not validation of the final post-firmware model. Unlabelled flags are not confirmed false positives.'); print('Saved outputs to',OUT)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
print("\nHISTORICAL POINT-LEVEL PROXY METRICS")
for method in ['iforest','zscore']:
    q=v.loc[v.scored & v[method+'_score'].notna()]
    y=q.labelled.astype(int); pred=q[method+'_flag'].astype(int); score=q[method+'_score']
    print(method, {k:round(float(x),5) for k,x in dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),f1=f1_score(y,pred,zero_division=0),roc_auc=roc_auc_score(y,score),average_precision=average_precision_score(y,score)).items()})
    print('Proxy confusion matrix (TN FP / FN TP):',confusion_matrix(y,pred,labels=[0,1]).tolist())
print('Unlabelled readings treated as negative proxies; not verified normal. Scores are threshold-relative, not calibrated probabilities.')
