from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
R=ROOT/'outputs/results'
raw=ROOT/'data/raw/telemetry.csv'
if not raw.exists(): raw=ROOT/'telemetry.csv'
d=pd.read_csv(raw,parse_dates=['timestamp_utc']); d['timestamp_utc']=pd.to_datetime(d.timestamp_utc,utc=True)
d.loc[d.batt_temp_C.eq(-999),'batt_temp_C']=np.nan
s=pd.read_csv(R/'detection_scores.csv',parse_dates=['timestamp_utc']); e=pd.read_csv(R/'candidate_events.csv',parse_dates=['start_utc','end_utc'])
b=d[(d.timestamp_utc>=pd.Timestamp('2026-09-23 00:05',tz='UTC')) & (d.timestamp_utc<pd.Timestamp('2026-09-26',tz='UTC'))]
cols=['batt_voltage_V','batt_current_A','batt_temp_C','soc_pct','solar_array_current_A','panel_temp_C']
# Descriptive deviations, not causal feature attribution. Match mode and eclipse state.
ref={}
for key,g in b.groupby(['mode','eclipse_flag']):
 if len(g)<30: continue
 med=g[cols].median(); scale=(g[cols]-med).abs().median()*1.4826
 ref[key]=(med,scale.clip(lower=pd.Series(dict(zip(cols,[.03,.1,.2,.2,.1,.5])))))
rows=[]
for _,a in e.iterrows():
 g=s[(s.timestamp_utc>=a.start_utc)&(s.timestamp_utc<=a.end_utc)&s['mode'].eq(a['mode'])]; z=[]
 for key,p in g.groupby(['mode','eclipse_flag']):
  if key in ref:
   med,scale=ref[key]; z.append((p[cols]-med)/scale)
 zz=pd.concat(z) if z else pd.DataFrame(columns=cols)
 rank=zz.abs().median().sort_values(ascending=False); top=rank.dropna().head(3).index
 evidence='; '.join(f'{c}: {zz[c].median():+.1f} robust SD (median signed)' for c in top)
 context='No documented coincident operation'; hypothesis='Multivariate deviation; investigate matched-regime signals'; confidence='Low'
 flags=str(a.get('rule_flags', ''))
 if 'voltage' in flags: hypothesis='Voltage excursion: regulator transient or measurement fault'; confidence='High for excursion; low for cause'
 elif 'temp_high' in flags: hypothesis='Thermal excursion: heater/control or sensor issue'; confidence='High for excursion; low for cause'
 elif a.start_utc.date()==pd.Timestamp('2026-10-09').date(): context='After OBC reboot and reported time-sync recovery'; hypothesis='Possible post-reboot state or telemetry discontinuity'; confidence='Low'
 elif a.start_utc>=pd.Timestamp('2026-10-11',tz='UTC'): hypothesis='Possible recurring orbital/load-related deviation amid declining eclipse voltage and SOC'; confidence='Medium for pattern; low for cause'
 if a.event_id==18: hypothesis='Sustained low voltage/SOC under discharge; investigate energy balance and capacity estimate'
 if a.event_id==5: context='Before planned SAFE entry at 05:45 UTC; not within rehearsal'
 rows.append(dict(event_id=a.event_id,start_utc=a.start_utc,end_utc=a.end_utc,severity=a.get('severity', 'High (provisional)' if ('voltage' in flags or 'temp_high' in flags) else 'Medium (provisional)'),matched_rows=len(zz),event_rows=len(g),eclipse_fraction=g.eclipse_flag.eq(1).mean(),top_regime_deviations=evidence,operational_context=context,suspected_cause=hypothesis,confidence=confidence))
out=pd.DataFrame(rows); out.to_csv(R/'event_explanations.csv',index=False)
print(out[['event_id','top_regime_deviations','suspected_cause']].to_string(index=False))
