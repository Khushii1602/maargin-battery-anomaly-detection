# MRG-SIM-1 Battery Telemetry Anomaly Detection

An unsupervised machine-learning pipeline for detecting unusual patterns in simulated spacecraft battery telemetry.

## Project Structure

```text
maargin_project/
├── data/
│   ├── raw/
│   │   ├── telemetry.csv
│   │   ├── labels_train.csv
│   │   └── ops_notes.md
│   └── processed/
│       ├── telemetry_cleaned.csv
│       └── telemetry_features.csv
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering(1).ipynb
│   └── 04_model_training_and_detection.ipynb
├── outputs/
│   ├── figures/
│   ├── models/
│   └── results/
├── run_model.py
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_model.py
```

## Methodology

- Loads and validates telemetry and operator labels.
- Converts timestamps to UTC and removes duplicate timestamps.
- Handles invalid battery thermistor readings (-999).
- Builds lag, past-only rolling, difference and interaction features.
- Uses a chronological training and detection split.
- Restricts model baselines to data after the documented firmware/EPS packet change.
- Trains separate Isolation Forest models for NOMINAL and PAYLOAD operating modes.
- Uses mode-specific 1st-percentile training score thresholds.
- Groups sustained anomaly flags into candidate events.
- Exports model scores, flagged readings, event summaries, plots and trained models.

SAFE mode is not scored because there are insufficient clean post-change training samples.

## Model Results

The completed run produced:

| Mode | Scored readings | Anomalies | Anomaly rate |
|---|---:|---:|---:|
| NOMINAL | 25,012 | 2,284 | 9.132% |
| PAYLOAD | 848 | 57 | 6.722% |
| SAFE | 0 | 0 | Not scored |

These are detection results, not supervised accuracy metrics.

## Outputs

- `outputs/results/detection_summary_by_mode.csv`
- `outputs/results/detection_scores.csv`
- `outputs/results/flagged_readings.csv`
- `outputs/results/candidate_events.csv`
- `outputs/results/daily_detection_trends.csv`
- `outputs/results/model_thresholds.csv`
- `outputs/results/training_baseline_scores.csv`
- `outputs/figures/mode_specific_anomaly_scores.png`
- `outputs/figures/battery_telemetry_detection_period.png`
- `outputs/models/`

## Interpretation Caution

Anomaly flags are investigation candidates, not confirmed spacecraft faults. The model is unsupervised and its threshold is a statistical operating point. Confirm candidate events against telemetry trends, the flight operations log, subsystem context and engineering limits before making causal claims.
