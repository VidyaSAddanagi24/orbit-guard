import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from orbitguard_ml.features import FEATURE_COLUMNS
from orbitguard_ml.detector import detect_anomalies

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "examples").mkdir(exist_ok=True)

ev = pd.read_csv(ROOT / "data" / "eval_scenarios.csv")

# Labels are used ONLY to pick demo rows; they are not written to the input file
normal = ev[ev.is_anomaly == 0].sample(4, random_state=1)
anomalous = ev[ev.is_anomaly == 1].sample(4, random_state=1)
rows = pd.concat([normal, anomalous]).sample(frac=1, random_state=2)

example_input = rows[FEATURE_COLUMNS].round(5).reset_index(drop=True)
example_input.to_csv(ROOT / "examples" / "example_input.csv", index=False)

result = detect_anomalies(example_input)
example_output = pd.concat([example_input, result.round(4)], axis=1)
example_output.to_csv(ROOT / "examples" / "example_output.csv", index=False)

print(example_output[["position_residual_km", "time_since_last_obs_s",
                      "is_anomaly", "anomaly_score"]])