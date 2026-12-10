import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from orbitguard_ml.detector import detect_anomalies

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
data = pd.read_csv(DATA_DIR / "eval_scenarios.csv")

# The detector gets the full table; extract_features drops labels itself
result = detect_anomalies(data)
print(result.head(5).round(3))
print()

# Quick peek only (the full evaluation is Stage 7).
# Ground-truth labels are used here for scoring, never as detector input.
peek = result.copy()
peek["truth"] = data["is_anomaly"]
print("Share flagged, truly normal rows:   ", round(peek[peek.truth == 0].is_anomaly.mean(), 3))
print("Share flagged, truly anomalous rows:", round(peek[peek.truth == 1].is_anomaly.mean(), 3))