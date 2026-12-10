# ORBITGUARD_ML: Anomaly Detection Module

Isolation Forest anomaly detector for ORBITGUARD tracking data.
**All training and evaluation data is SIMULATED, not real satellite observations.**

## What it does
Takes tracking features and returns, for each observation:
- `is_anomaly`: True if the observation looks unusual compared with normal tracking
- `anomaly_score`: higher means more unusual (above 0 means flagged)

## What it does NOT do
- It does not predict collisions. Collision-risk estimation is a separate task.
- The score is a ranking, not a calibrated probability.
- It is unsupervised: it learns normal behaviour only. It does not identify manoeuvre types.
- Known limitation: the score saturates for values far outside the training range,
  so a long observation gap on its own (all other features normal) may not be flagged.
  Recall on simulated gap scenarios was 0.90, and an isolated 1200 s gap was missed.
  A fixed safety rule for gaps could be added later as a hybrid check.
## Install
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Use the pinned scikit-learn version. The model file may not load on other versions.

## Usage
```python
import pandas as pd
from orbitguard_ml.detector import detect_anomalies

features_df = pd.read_csv("examples/example_input.csv")
result = detect_anomalies(features_df)   # columns: is_anomaly, anomaly_score
```
The result has the same index as the input, so it can be joined back:
`tracks = tracks.join(result)`

## Required input columns (units matter)
| Column | Unit |
|---|---|
| position_residual_km | km |
| velocity_residual_kms | km/s |
| position_uncertainty_km | km |
| residual_growth_5step_km | km (current residual minus residual 5 observations ago) |
| time_since_last_obs_s | seconds |
| orbital_deviation_km | km |

Extra columns are ignored. Only tracking-system features may be used; never pass
simulation ground truth. Missing values are filled with training medians.
Negative values (except residual growth) or missing columns raise ValueError.

## Folder structure
```
orbitguard_ml/   package: features.py, detector.py, evaluation.py, data_generation.py
models/          isolation_forest.joblib (trained model)
scripts/         generate_dataset, train_model, evaluate_model, make_example
data/            simulated datasets
examples/        example_input.csv, example_output.csv
tests/           pytest tests
```
Keep `models/` next to `orbitguard_ml/`, or pass `model_path=` to `detect_anomalies`.

## Retrain and evaluate
```
python scripts\generate_dataset.py
python scripts\train_model.py
python scripts\evaluate_model.py
```
Fixed random seeds make results reproducible.

## Evaluation summary (SIMULATED held-out scenarios)
- Obvious anomalies: Isolation Forest F1 0.94, simple rule baseline F1 0.97
- Subtle combined anomalies: Isolation Forest recall 1.0, rule baseline recall 0.0
- False-positive rate about 1.2%, set by `contamination=0.01`
Real-world validation on real tracking data has not been done.