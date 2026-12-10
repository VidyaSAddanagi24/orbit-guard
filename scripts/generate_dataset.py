import sys
from pathlib import Path

# Lets this script find the orbitguard_ml package one folder up
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from orbitguard_ml.data_generation import make_dataset
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Training set: NORMAL scenarios only. Evaluation set: held-out, different seed.
train = make_dataset(n_normal=40, n_anomalous=0, seed=42, prefix="TRAIN")
evaluation = make_dataset(n_normal=20, n_anomalous=18, seed=123, prefix="EVAL")

train.to_csv(DATA_DIR / "train_normal.csv", index=False)
evaluation.to_csv(DATA_DIR / "eval_scenarios.csv", index=False)

print("Train rows:", len(train), "| scenarios:", train["scenario_id"].nunique())
print("Eval rows:", len(evaluation), "| scenarios:", evaluation["scenario_id"].nunique())
print()
print(evaluation.groupby("scenario_type")["is_anomaly"].agg(["count", "sum"]))
print()
print(evaluation.groupby("is_anomaly")[
    ["position_residual_km", "position_uncertainty_km", "time_since_last_obs_s"]
].mean())