from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
import joblib
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
if not (RAW / 'telemetry.csv').exists() and (ROOT / 'telemetry.csv').exists(): RAW = ROOT
OUT = ROOT / 'outputs'
RESULTS = OUT / 'results'
FIGURES = OUT / 'figures'
MODELS = OUT / 'models'
for p in (RAW, RESULTS, FIGURES, MODELS): p.mkdir(parents=True, exist_ok=True)

TRAIN_START = pd.Timestamp('2026-09-01 00:00:00', tz='UTC')
TRAIN_END = pd.Timestamp('2026-09-26 00:00:00', tz='UTC')
DETECTION_START = TRAIN_END
DETECTION_END = pd.Timestamp('2026-10-16 00:00:00', tz='UTC')

# 1. Load and validate source data
# The assignment data are intentionally not committed to this public repository.
# Fail early with exact file locations instead of an opaque pandas FileNotFoundError.
required_input_files = [RAW / 'telemetry.csv', RAW / 'labels_train.csv']
missing_input_files = [str(path.relative_to(ROOT)) for path in required_input_files if not path.exists()]
if missing_input_files:
    raise FileNotFoundError(
        "Missing assignment input file(s): " + ", ".join(missing_input_files) +
        "\\nDownload the supplied Maargin files and place telemetry.csv and "
        "labels_train.csv in data/raw/ (create the folder if needed). "
        "See the README 'Reproduce the analysis' section. "
        "ops_notes.md is operational reference material and is not read by this script."
    )
raw = pd.read_csv(RAW / 'telemetry.csv')
labels = pd.read_csv(RAW / 'labels_train.csv')
required_label_columns = {'start_utc', 'end_utc'}
missing_label_columns = required_label_columns - set(labels.columns)
if missing_label_columns:
    raise ValueError(f"Missing required label columns: {sorted(missing_label_columns)}")
required = {'timestamp_utc','mode','batt_voltage_V','batt_current_A','batt_temp_C','soc_pct','solar_array_current_A','panel_temp_C'}
missing = required - set(raw.columns)
if missing: raise ValueError(f'Missing required telemetry columns: {sorted(missing)}')
raw['timestamp_utc'] = pd.to_datetime(raw['timestamp_utc'], utc=True, errors='coerce')
raw = raw.dropna(subset=['timestamp_utc']).sort_values('timestamp_utc').drop_duplicates('timestamp_utc').reset_index(drop=True)
if raw.empty:
    raise ValueError('No valid telemetry timestamps remain after parsing timestamp_utc.')
if raw.timestamp_utc.min() > TRAIN_START or raw.timestamp_utc.max() < DETECTION_END - pd.Timedelta(minutes=1):
    raise ValueError(
        f"Telemetry must span the full assignment window {TRAIN_START} through "
        f"{DETECTION_END - pd.Timedelta(minutes=1)} UTC; found "
        f"{raw.timestamp_utc.min()} through {raw.timestamp_utc.max()}."
    )
for c in raw.columns:
    if c not in ('timestamp_utc','mode'):
        raw[c] = pd.to_numeric(raw[c], errors='coerce')
# ICD says -999 means invalid battery thermistor reading.
raw.loc[raw['batt_temp_C'] == -999, 'batt_temp_C'] = np.nan
# Missing eclipse_flag is expected during the documented logging bug; retain a missingness indicator.
if 'eclipse_flag' in raw:
    raw['eclipse_flag_missing'] = raw['eclipse_flag'].isna().astype('int8')
    raw['eclipse_flag'] = raw['eclipse_flag'].fillna(-1)
else:
    raw['eclipse_flag_missing'] = 1
    raw['eclipse_flag'] = -1

labels['start_utc'] = pd.to_datetime(labels['start_utc'], utc=True, errors='coerce')
labels['end_utc'] = pd.to_datetime(labels['end_utc'], utc=True, errors='coerce')
if labels[['start_utc', 'end_utc']].isna().any().any():
    raise ValueError('Training labels contain invalid start_utc or end_utc timestamps.')
if (labels['end_utc'] < labels['start_utc']).any():
    raise ValueError('Training labels contain an end_utc earlier than start_utc.')
if ((labels['start_utc'] < TRAIN_START) | (labels['end_utc'] >= TRAIN_END)).any():
    raise ValueError('Training labels must fall entirely within 2026-09-01 through 2026-09-25 UTC; detection-period labels must not be used.')

# 2. Causal feature engineering: all rolling features use current/past data only.
df = raw.copy()
df['hour_sin'] = np.sin(2*np.pi*df['timestamp_utc'].dt.hour/24)
df['hour_cos'] = np.cos(2*np.pi*df['timestamp_utc'].dt.hour/24)
df['minute_sin'] = np.sin(2*np.pi*df['timestamp_utc'].dt.minute/60)
df['minute_cos'] = np.cos(2*np.pi*df['timestamp_utc'].dt.minute/60)
sensors = ['batt_voltage_V','batt_current_A','batt_temp_C','soc_pct','solar_array_current_A','panel_temp_C']
# Reset history at telemetry gaps and firmware transition.
segment = (df.timestamp_utc.diff().ne(pd.Timedelta(minutes=1)) | df.timestamp_utc.ge(pd.Timestamp('2026-09-23 00:05',tz='UTC')).ne(df.timestamp_utc.shift().ge(pd.Timestamp('2026-09-23 00:05',tz='UTC')))).cumsum()
for c in sensors:
    grouped = df.groupby(segment)[c]
    for lag in (1,5,15):
        df[f'{c}_lag_{lag}'] = grouped.shift(lag)
        df[f'{c}_diff_{lag}'] = grouped.diff(lag)
    for w in (5,15,60):
        df[f'{c}_rolling_mean_{w}'] = grouped.transform(lambda x: x.shift(1).rolling(w,min_periods=max(2,w//5)).mean())
        df[f'{c}_rolling_std_{w}'] = grouped.transform(lambda x: x.shift(1).rolling(w,min_periods=max(3,w//5)).std())
df['voltage_current_product'] = df['batt_voltage_V'] * df['batt_current_A']
df['battery_panel_temp_diff'] = df['batt_temp_C'] - df['panel_temp_C']
df['abs_batt_current_A'] = df['batt_current_A'].abs()
post_firmware = df['timestamp_utc'] >= pd.Timestamp('2026-09-23 00:05:00', tz='UTC')
df['discharge_current_A'] = df['batt_current_A'].clip(lower=0).where(post_firmware)
df['charge_current_A'] = (-df['batt_current_A'].clip(upper=0)).where(post_firmware)
df['discharge_power_W'] = df['batt_voltage_V'] * df['discharge_current_A']
df['charge_power_W'] = df['batt_voltage_V'] * df['charge_current_A']
df['is_eclipse'] = df['eclipse_flag'].eq(1).astype(int)
df['is_sunlight'] = df['eclipse_flag'].eq(0).astype(int)
df['soc_change_5min'] = df.groupby(segment)['soc_pct'].diff(5)
df['soc_change_15min'] = df.groupby(segment)['soc_pct'].diff(15)
df['thermal_rate_5min'] = df.groupby(segment)['batt_temp_C'].diff(5) / 5


# Do not use raw calendar counters or the categorical operating mode as model inputs.
exclude = {'timestamp_utc','mode','hour','minute','day','month','day_of_week','hour_sin','hour_cos','minute_sin','minute_cos'}
feature_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in exclude]
# Remove near-constant and overwhelmingly-missing features using training data only.
train_mask = (df.timestamp_utc >= TRAIN_START) & (df.timestamp_utc < TRAIN_END)
test_mask = (df.timestamp_utc >= DETECTION_START) & (df.timestamp_utc < DETECTION_END)
train = df.loc[train_mask].copy()
test = df.loc[test_mask].copy()
if train.empty or test.empty: raise ValueError('Train or detection split is empty; check timestamp coverage.')
labelled = pd.Series(False, index=train.index)
for _, e in labels.iterrows():
    labelled |= train.timestamp_utc.between(e.start_utc, e.end_utc, inclusive='both')
train['known_labelled_event'] = labelled.astype(int)
normal = train[(train['mode'] == 'NOMINAL') & (~labelled)].copy()
# Training by mode is important: PAYLOAD and SAFE have different legitimate load profiles.
# Include only features with useful variance in the nominal baseline, then retain those present for each mode.
feature_cols = [c for c in feature_cols if normal[c].nunique(dropna=True) > 1 and normal[c].isna().mean() < .30]
if len(feature_cols) < 5: raise ValueError(f'Too few usable features after training-only feature filtering: {len(feature_cols)}')

# 3. Train one Isolation Forest per operating mode to avoid comparing unlike operating regimes.
models, thresholds, train_score_frames, baseline_counts = {}, {}, [], {}
MODEL_BASELINE_START = pd.Timestamp('2026-09-23 00:05:00', tz='UTC')  # FSW v2.3.1 / EPS packet change
for mode in sorted(train['mode'].dropna().unique()):
    fit_df = train[(train['mode'] == mode) & (train.timestamp_utc >= MODEL_BASELINE_START) & (~labelled)].copy()
    if len(fit_df) < 100:
        print(f'Skipping mode {mode}: only {len(fit_df)} clean training samples.')
        continue
    X = fit_df[feature_cols].replace([np.inf,-np.inf], np.nan)
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler()),
        ('iforest', IsolationForest(n_estimators=300, contamination='auto', random_state=42, n_jobs=-1))
    ])
    pipe.fit(X)
    scores = pipe.decision_function(X)
    threshold = float(np.nanpercentile(scores, 1.0))
    models[mode] = pipe; thresholds[mode] = threshold; baseline_counts[mode] = len(fit_df)
    train_score_frames.append(pd.DataFrame({'index':fit_df.index,'timestamp_utc':fit_df.timestamp_utc,'mode':mode,'anomaly_score':scores,'is_anomaly':(scores < threshold).astype(int)}))
    joblib.dump(pipe, MODELS / f'isolation_forest_{mode.lower()}.joblib')
if not models: raise RuntimeError('No operating mode had enough clean training samples.')

# 4. Score the held-out detection period.
test['anomaly_score'] = np.nan
test['threshold'] = np.nan
test['is_anomaly'] = np.nan
for mode, pipe in models.items():
    idx = test.index[test['mode'] == mode]
    if len(idx) == 0: continue
    X = test.loc[idx, feature_cols].replace([np.inf,-np.inf], np.nan)
    scores = pipe.decision_function(X)
    test.loc[idx, 'anomaly_score'] = scores
    test.loc[idx, 'threshold'] = thresholds[mode]
    test.loc[idx, 'is_anomaly'] = (scores < thresholds[mode]).astype(int)
test['is_anomaly'] = pd.to_numeric(test['is_anomaly'], errors='coerce')

# 5. Independent engineering guardrails; keep separate from ML flag for transparent review.
# Broad physical plausibility limits are diagnostic only, not used to train the ML model.
test['rule_flags'] = ''
checks = {
    'battery_voltage_low': test['batt_voltage_V'] < 26.5,
    'battery_voltage_high': test['batt_voltage_V'] > 29.5,
    'battery_soc_low': test['soc_pct'] < 70,
    'battery_temp_invalid': test['batt_temp_C'].isna(),
    'battery_temp_high': test['batt_temp_C'] > 35,
}
for name, mask in checks.items():
    test.loc[mask, 'rule_flags'] = test.loc[mask, 'rule_flags'].apply(lambda s: (s+';'+name).strip(';'))

# 6. Merge consecutive model flags into candidate events (gaps <= 5 minutes).
# Hybrid anomaly detection: ML + engineering guardrails
test['ml_flag'] = test['is_anomaly'].eq(1)

test['engineering_flag'] = (
    test['rule_flags'].str.contains(
        'battery_voltage_low|battery_voltage_high|'
        'battery_soc_low|battery_temp_high',
        regex=True,
        na=False
    )
)

test['sensor_fault_flag'] = test['batt_temp_C'].isna()

test['hybrid_anomaly'] = (
    test['ml_flag'] | test['engineering_flag']
).astype(int)

flagged = test[
    test['hybrid_anomaly'] == 1
].sort_values('timestamp_utc').copy()
events=[]
if not flagged.empty:
    flagged['gap_min'] = flagged.timestamp_utc.diff().dt.total_seconds().div(60)
    flagged['event_group'] = (flagged.gap_min.isna() | (flagged.gap_min > 5) | (flagged['mode'] != flagged['mode'].shift())).cumsum()
    for gid, g in flagged.groupby('event_group'):
        if len(g) < 10 and not g.engineering_flag.any(): continue
        start, end = g.timestamp_utc.min(), g.timestamp_utc.max()
        duration = (end-start).total_seconds()/60 + 1
        mean_score = float(g.anomaly_score.mean())
        mode = g['mode'].mode().iloc[0]
        event = {'event_id':len(events)+1,'start_utc':start,'end_utc':end,'duration_min':round(duration,1),'mode':mode,'flagged_readings':len(g),'mean_anomaly_score':round(mean_score,5),
                 'min_batt_voltage_V':round(g.batt_voltage_V.min(),3),'mean_batt_current_A':round(g.batt_current_A.mean(),3),'min_soc_pct':round(g.soc_pct.min(),2),'max_batt_temp_C':round(g.batt_temp_C.max(),2) if g.batt_temp_C.notna().any() else np.nan,
                 'rule_flags':';'.join(sorted({x for v in g.rule_flags for x in v.split(';') if x}))}
        causes = {'battery_temp_high':'Abnormal heating; inspect thermal control', 'battery_voltage_low':'Voltage sag; inspect discharge and measurement integrity', 'battery_voltage_high':'Possible charging regulation anomaly', 'battery_soc_low':'Low reported charge; inspect energy balance'}
        matched = [description for flag, description in causes.items() if flag in event['rule_flags']]
        event['suspected_cause'] = '; '.join(matched) or 'Multivariate deviation; requires review'
        event['severity'] = 'High (provisional)' if matched else 'Medium (provisional)'
        event['ml_flagged_readings'] = int(g.ml_flag.sum())
        event['engineering_flagged_readings'] = int(g.engineering_flag.sum())
        event['detection_source'] = 'ML + Engineering' if g.ml_flag.any() and g.engineering_flag.any() else ('Engineering' if g.engineering_flag.any() else 'ML')
        events.append(event)
events_df=pd.DataFrame(events)

# 7. Export transparent outputs.
train_scores_df = pd.concat(train_score_frames, ignore_index=True) if train_score_frames else pd.DataFrame()
mode_summary = test.groupby('mode').agg(readings=('is_anomaly','size'), scored_readings=('anomaly_score','count'), anomalies=('is_anomaly','sum'), anomaly_rate_pct=('is_anomaly',lambda s: 100*s.mean()), mean_score=('anomaly_score','mean')).reset_index()
mode_summary = mode_summary.merge(test.groupby('mode').agg(engineering_alerts=('engineering_flag','sum'), hybrid_alerts=('hybrid_anomaly','sum'), invalid_temperature=('sensor_fault_flag','sum')).reset_index(),on='mode')
mode_summary['model_status'] = np.where(mode_summary['scored_readings'] > 0, 'scored', 'not_scored_no_post_change_baseline')
mode_summary.to_csv(RESULTS/'detection_summary_by_mode.csv',index=False)
daily_summary = test.assign(date=test.timestamp_utc.dt.floor('D')).groupby(['date','mode']).agg(readings=('batt_voltage_V','size'), anomaly_rate_pct=('is_anomaly',lambda s:100*s.mean()), batt_voltage_median=('batt_voltage_V','median'), batt_current_median=('batt_current_A','median'), batt_temp_median=('batt_temp_C','median'), soc_median=('soc_pct','median'), solar_current_median=('solar_array_current_A','median')).reset_index()
daily_summary.to_csv(RESULTS/'daily_detection_trends.csv',index=False)
test.to_csv(RESULTS/'detection_scores.csv',index=False)
test.loc[test.sensor_fault_flag,['timestamp_utc','mode','rule_flags']].to_csv(RESULTS/'sensor_quality_alerts.csv',index=False)
flagged.to_csv(RESULTS/'flagged_readings.csv',index=False)
events_df.to_csv(RESULTS/'candidate_events.csv',index=False)
train_scores_df.to_csv(RESULTS/'training_baseline_scores.csv',index=False)
pd.DataFrame([{'mode':m,'training_threshold':t,'clean_training_rows':baseline_counts[m]} for m,t in thresholds.items()]).to_csv(RESULTS/'model_thresholds.csv',index=False)

# Plot score traces per mode.
fig, axes = plt.subplots(len(models),1,figsize=(15,4*len(models)),sharex=True)
if len(models)==1: axes=[axes]
for ax,(mode,pipe) in zip(axes,models.items()):
    part=test[test['mode']==mode]
    ax.plot(part.timestamp_utc,part.anomaly_score,lw=.7,label=f'{mode} score')
    ax.axhline(thresholds[mode],color='red',ls='--',label='Mode-specific 1st percentile threshold')
    ax.set_title(f'{mode}: held-out anomaly score')
    ax.set_ylabel('Decision score'); ax.legend()
axes[-1].set_xlabel('Timestamp (UTC)')
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIGURES/'mode_specific_anomaly_scores.png',dpi=180); plt.close(fig)

# Plot core EPS signals through the detection interval.
fig, axes=plt.subplots(4,1,figsize=(15,12),sharex=True)
for ax,col in zip(axes,['batt_voltage_V','batt_current_A','batt_temp_C','soc_pct']):
    ax.plot(test.timestamp_utc,test[col],lw=.7)
    ax.set_ylabel(col); ax.grid(alpha=.25)
axes[-1].set_xlabel('Timestamp (UTC)'); fig.suptitle('Battery telemetry — detection period')
fig.tight_layout(); fig.savefig(FIGURES/'battery_telemetry_detection_period.png',dpi=180); plt.close(fig)

print('DATA SHAPES', {'raw':raw.shape,'train':train.shape,'detection':test.shape,'features':len(feature_cols)})
print('\nTRAIN LABELLED ROWS',int(labelled.sum()),'BASELINE ROWS',len(normal))
print('\nMODE THRESHOLDS')
print(pd.read_csv(RESULTS/'model_thresholds.csv').to_string(index=False))
print('\nDETECTION SUMMARY')
print(mode_summary.round(3).to_string(index=False))
print('\nDAILY TREND SNAPSHOT (NOMINAL)')
print(daily_summary[daily_summary['mode']=='NOMINAL'].tail(10).round(3).to_string(index=False))
print('\nCANDIDATE EVENTS')
print(events_df.to_string(index=False) if not events_df.empty else 'No events met minimum duration rule')
print('\nOUTPUTS',RESULTS,FIGURES,MODELS)
# Persistent monitoring, matched by nominal eclipse regime.
baseline = train[(train['mode']=='NOMINAL') & (train.timestamp_utc>=MODEL_BASELINE_START) & (train.known_labelled_event==0) & (train.eclipse_flag==1)]
monitor = test[(test['mode']=='NOMINAL') & (test.eclipse_flag==1)]
bv, bs = baseline.batt_voltage_V.median(), baseline.soc_pct.median()
health = monitor.groupby(monitor.timestamp_utc.dt.floor('D')).agg(readings=('batt_voltage_V','size'),voltage_median=('batt_voltage_V','median'),soc_median=('soc_pct','median'),current_median=('batt_current_A','median')).rename_axis('date').asfreq('D').reset_index()
health['voltage_drop_V']=bv-health.voltage_median
health['soc_drop_pct_points']=bs-health.soc_median
health['daily_warning']=(health.voltage_drop_V>.30)&(health.soc_drop_pct_points>2)&(health.readings>=100)
health['persistent_warning']=health.daily_warning.rolling(3,min_periods=3).sum().eq(3)
health.to_csv(RESULTS/'persistent_battery_health.csv',index=False)

# Recreate the persistent-health figure from the same data as the CSV.
# Both panels are restricted to NOMINAL eclipse observations for regime matching.
fig, ax1 = plt.subplots(figsize=(13, 5))
ax1.plot(health['date'], health['voltage_median'], marker='o', lw=1.8,
         label='Daily median battery voltage (V)')
ax1.axhline(bv, ls='--', lw=1.2, label=f'Reference median: {bv:.3f} V')
ax1.set_ylabel('Battery voltage (V)')
ax1.set_xlabel('Date (UTC)')
ax1.grid(alpha=.25)
ax2 = ax1.twinx()
ax2.plot(health['date'], health['soc_median'], marker='s', lw=1.5,
         label='Daily median state of charge (%)')
ax2.axhline(bs, ls=':', lw=1.2, label=f'Reference median: {bs:.2f}%')
ax2.set_ylabel('State of charge (%)')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=8)
ax1.set_title('NOMINAL mode — eclipse battery-health trend (descriptive)')
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIGURES/'battery_health_by_regime.png', dpi=180)
plt.close(fig)

print('PERSISTENT BATTERY HEALTH MONITORING',bv,bs)
print(health.round(3).to_string(index=False))
