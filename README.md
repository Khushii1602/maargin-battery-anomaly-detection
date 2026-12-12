# \# Satellite Battery Anomaly Detection

# 

# Maargin AI/ML Internship – Take-Home Assignment

# 

# \*\*Author:\*\* Khushi Jha

# 

# \## Project Overview

# 

# This project develops a hybrid anomaly detection framework for satellite battery telemetry using machine learning, engineering rules, operational context and persistent battery health monitoring.

# 

# The objective is to identify abnormal battery behaviour, investigate potential causes and provide actionable recommendations for satellite operators.

# 

# \## Dataset

# 

# \- Total telemetry readings: 60,960

# \- Development period: September 1–25, 2026

# \- Detection period: September 26–October 15, 2026

# \- Sampling frequency: One minute

# \- Engineered features: 88

# 

# \## Methodology

# 

# 1\. Exploratory data analysis and operational context review.

# 2\. Missing-value handling and invalid sensor reading identification.

# 3\. Gap-aware temporal and physics-informed feature engineering.

# 4\. Firmware-aware baseline selection.

# 5\. Mode-specific Isolation Forest models.

# 6\. Engineering threshold-based anomaly detection.

# 7\. Event aggregation and provisional severity classification.

# 8\. Persistent battery health monitoring.

# 9\. Regime-matched event explainability.

# 

# \## Project Structure

# 

# \- `data/raw/` — Original telemetry, historical labels and operational notes.

# \- `data/processed/` — Intermediate preprocessing outputs.

# \- `notebooks/` — Exploratory analysis, preprocessing, feature engineering and final detection workflow.

# \- `outputs/figures/` — Generated visualizations.

# \- `outputs/results/` — Detection results, event explanations and validation summaries.

# \- `outputs/models/` — Trained Isolation Forest models.

# \- `report/` — Technical report.

# \- `run\_model.py` — Canonical anomaly detection pipeline.

# \- `validate\_model.py` — Historical validation and statistical baseline comparison.

# \- `validate\_subsystems.py` — Alternative detector experiment.

# \- `explain\_events.py` — Event-level explanation and suspected cause analysis.

# 

# \## Installation

# 

# Clone the repository:

# 

# ```bash

# git clone https://github.com/Khushii1602/maargin-battery-anomaly-detection.git

# cd maargin-battery-anomaly-detection

# pip install -r requirements.txt

# ```

# 

# Place the original assignment data in `data/raw/`:

# 

# \- telemetry.csv

# \- labels\_train.csv

# \- ops\_notes.md

# 

# \## Reproduce the Results

# 

# Execute the following commands from the project root:

# 

# ```bash

# python run\_model.py

# python validate\_model.py

# python validate\_subsystems.py

# python explain\_events.py

# ```

# 

# Notebook 04 also executes the canonical scripts in sequence. The Python scripts are the authoritative implementation of the final model.

# 

# \## Key Findings

# 

# | Metric | Result |

# |---|---:|

# | Detection-period readings | 26,220 |

# | Engineered features | 88 |

# | Hybrid flagged readings | 3,052 |

# | Candidate anomaly events | 46 |

# | High-severity candidate events | 4 |

# | Medium-severity candidate events | 42 |

# | Invalid temperature readings | 15 |

# | Historical proxy events detected by Isolation Forest | 2/2 |

# | Historical proxy events detected by Z-score baseline | 0/2 |

# 

# \### Major Observations

# 

# \- September 29: Abnormal battery voltage excursions.

# \- October 7: Thermal excursions reaching 41.65°C.

# \- October 9: Sustained multivariate deviation following a documented reboot, with causality unconfirmed.

# \- October 12: Sustained low battery voltage and state of charge during discharge.

# \- October 15: Recurring deviations potentially associated with orbital conditions and declining battery performance.

# 

# \### Persistent Battery Health

# 

# Persistent warnings began on October 7 and continued through October 15.

# 

# Compared with the reference eclipse baseline, October 15 showed:

# 

# \- Median battery voltage decline: 0.607 V.

# \- Median state-of-charge decline: 4.32 percentage points.

# \- Relatively stable median discharge current.

# 

# These observations warrant investigation of battery capacity, charging efficiency, energy balance and telemetry calibration.

# 

# \## Historical Validation

# 

# | Metric | Isolation Forest | Robust Z-score |

# |---|---:|---:|

# | Proxy accuracy | 96.23% | 98.26% |

# | Proxy precision | 3.57% | 0% |

# | Proxy recall | 4.60% | 0% |

# | Proxy F1-score | 4.02% | 0% |

# | ROC-AUC | 0.6499 | 0.6193 |

# | Historical events detected | 2/2 | 0/2 |

# 

# The historical experiment uses limited proxy labels and a separate historical model configuration. These metrics do not represent the accuracy of the final detection-period model.

# 

# An additional subsystem-specific detector was evaluated but rejected because it reduced event coverage. Combining it with the historical Isolation Forest increased the unlabelled alert rate without improving event coverage.

# 

# \## Limitations

# 

# \- Detection-period ground-truth labels are unavailable.

# \- Historical validation includes only two labelled events.

# \- Point-level recall is limited.

# \- SAFE mode has insufficient post-firmware baseline data for ML scoring.

# \- Unlabelled alerts cannot be classified as confirmed false positives.

# \- Severity classifications and suspected causes are provisional.

# \- Regime-matched deviations provide descriptive evidence rather than causal feature attribution.

# \- Orbital phase and operational changes may contribute to recurring anomalies.

# \- The detection-period results informed exploratory refinements; they are not an untouched independent test.

# 

# \## Operator Recommendations

# 

# \- Investigate voltage regulation and thermal control excursions.

# \- Review reboot-related telemetry and calibration changes.

# \- Monitor eclipse-specific voltage and state-of-charge trends.

# \- Compare battery performance across matched orbital conditions.

# \- Investigate charging efficiency and available battery capacity.

# \- Obtain operator-confirmed event labels for future model validation.

# 

# \## Conclusion

# 

# The framework combines statistical anomaly detection, engineering knowledge and temporal health monitoring to identify both transient deviations and persistent battery performance changes.

# 

# The resulting candidate events are intended to support operator investigation rather than provide autonomous fault diagnosis.

