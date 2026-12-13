# Satellite Battery Anomaly Detection

Maargin AI/ML internship take-home assignment · Khushi Jha

A hybrid telemetry monitoring pipeline for identifying transient battery anomalies and persistent changes in battery health. The approach combines mode-specific Isolation Forest models, engineering checks and operational context to produce an interpretable event register for satellite operators.

## Results at a glance

| Metric | Result |
| :--- | ---: |
| Total telemetry readings | 60,960 |
| Detection-period readings | 26,220 |
| Engineered features | 88 |
| Hybrid flagged readings | 3,052 |
| Candidate events | 46 |
| High / medium severity candidates | 4 / 42 |
| Invalid temperature readings (reported separately) | 15 |

All events and severity assignments are provisional, not confirmed faults.

## Methodology

1. **Preprocessing:** identify invalid measurements, preserve telemetry gaps and account for operational changes.
2. **Feature engineering:** construct gap-aware lag, difference, rolling-statistic and physics-informed features.
3. **Baseline selection:** use clean post-firmware development samples, separated by operating mode.
4. **Detection:** combine mode-specific Isolation Forest flags (the lowest 1st-percentile training-score threshold) with independent engineering threshold checks; a reading is a hybrid alert if either source flags it.
5. **Event aggregation:** consolidate flagged readings into candidate events and assign provisional severity.
6. **Interpretation:** compare event measurements with matched operating regimes and monitor persistent eclipse-specific voltage and state-of-charge changes.

The development period is September 1–25, 2026; the detection period is September 26–October 15, 2026. Telemetry is sampled at one-minute intervals. The final ML models use post-firmware development data beginning September 23 at 00:05 UTC. The current training outputs contain 3,943 clean NOMINAL baseline readings and only 132 PAYLOAD baseline readings. PAYLOAD results should therefore be treated as exploratory and interpreted cautiously. SAFE mode is not ML-scored because it has no suitable post-firmware baseline. Invalid thermistor readings are exported separately and are not counted as hybrid anomaly alerts.

## Findings

| Date (UTC) | Observation |
| :--- | :--- |
| Sep 29 | Voltage excursions, including 32.074 V and 25.024 V |
| Oct 7 | Thermal excursions reaching 41.65 °C |
| Oct 9 | Sustained multivariate deviation after a documented reboot; causality unconfirmed |
| Oct 12 | Sustained discharge event with voltage reaching 26.521 V and SOC reaching 71.21% |
| Oct 15 | Recurring deviations potentially associated with orbital conditions |

No candidate event met the event-register criteria on September 26–28; this is not proof that every telemetry reading in that interval was nominal.

Persistent battery-health warnings occurred on nine consecutive days, October 7–15. By October 15, median eclipse voltage had declined by 0.607 V and median SOC by 4.32 percentage points relative to the reference baseline, while median discharge current remained relatively stable.

![Battery health by operating regime](outputs/figures/battery_health_by_regime.png)

Additional visualizations: [Telemetry overview](outputs/figures/battery_telemetry_detection_period.png) · [Mode-specific anomaly scores](outputs/figures/mode_specific_anomaly_scores.png).

## Historical validation

| Proxy metric | Isolation Forest | Robust Z-score |
| :--- | ---: | ---: |
| Event coverage | 2/2 | 0/2 |
| Point-level precision | 3.57% | 0% |
| Point-level recall | 4.60% | 0% |
| F1-score | 0.0402 | 0 |
| ROC-AUC | 0.6499 | 0.6193 |
| Unlabelled flag rate | 2.17% | 0.02% |

These results describe a separate historical proxy experiment, not the accuracy of the final post-firmware model. Only two labelled historical events are available, and unlabelled readings are not verified negatives. Low point-level recall remains a limitation.

A subsystem-specific detector was also tested and rejected: it missed the historical power event, while combining it with the historical Isolation Forest increased the unlabelled alert rate without improving event coverage.

## Repository structure

```text
.
├── data/raw/                 # Original assignment inputs (provided separately)
├── notebooks/                # EDA, preprocessing, features and final workflow
├── outputs/
│   ├── figures/              # Diagnostic visualizations
│   ├── models/               # Trained estimators
│   └── results/              # Event register, scores and validation
├── report/                   # Technical report
├── run_model.py              # Canonical detection pipeline
├── validate_model.py         # Historical proxy validation
├── validate_subsystems.py    # Alternative detector experiment
├── explain_events.py         # Regime-matched event explanations
└── requirements.txt
```

## Reproduce the analysis

Clone the repository and install dependencies:

```bash
git clone https://github.com/Khushii1602/maargin-battery-anomaly-detection.git
cd maargin-battery-anomaly-detection
python -m pip install -r requirements.txt
```

Place `telemetry.csv` and `labels_train.csv` in `data/raw/` (create the folder if needed). The script reads these two files. Keep `ops_notes.md` alongside them for manual operational interpretation; it is not parsed by the current scripts. The supplied assignment inputs are excluded from this public repository.

Run from the repository root:

```bash
python run_model.py
python validate_model.py
python validate_subsystems.py
python explain_events.py
```

The notebook `notebooks/04_model_training_and_detection.ipynb` runs the four scripts in sequence and displays their outputs. The scripts are the authoritative implementation. `run_model.py` validates the required input files, timestamp coverage and training-label date range before modelling. It writes the event register, per-mode summary, persistent-health CSV and diagnostic figures, including `battery_health_by_regime.png`. `explain_events.py` writes the separate descriptive event explanations. Dependencies are currently unpinned; install them in a clean virtual environment.

## Deliverables

| Artifact | Description |
| :--- | :--- |
| [Technical report](report/Khushi_Jha_Maargin_Report.docx) | Methodology, findings, event register and operator recommendations |
| [Persistent-health figure](outputs/figures/battery_health_by_regime.png) | Eclipse-regime voltage and state-of-charge trend |
| [Candidate events](outputs/results/candidate_events.csv) | Start/end times, severity and suspected causes |
| [Event explanations](outputs/results/event_explanations.csv) | Regime-matched descriptive evidence |
| [Persistent battery health](outputs/results/persistent_battery_health.csv) | Daily eclipse-specific health indicators |
| [Validation summary](outputs/results/validation_summary.csv) | Historical event coverage and alert rates |
| [Sensor quality alerts](outputs/results/sensor_quality_alerts.csv) | Invalid sensor readings |

## Limitations and operational use

Detection-period labels are unavailable, and exploratory refinements were informed by inspection of detection-period outputs. The final results therefore do not constitute an independent performance evaluation. Engineering thresholds are provisional; regime-matched deviations are descriptive, not causal attribution. Orbital phase, telemetry calibration and operating changes may influence the observed patterns.

The recommended next steps are to investigate voltage regulation and thermal control, review reboot-related telemetry, compare matched orbital conditions, and assess battery energy balance and capacity. Operator-confirmed labels would support subsequent validation and threshold calibration.

The pipeline is intended to support human investigation, not autonomous fault diagnosis. The 46 events are candidate groups, not 46 confirmed battery failures. The historical proxy experiment covers only two labelled events, and the detection period has no ground-truth labels. Reported alert rates and event counts are descriptive outputs, not validated production performance.
