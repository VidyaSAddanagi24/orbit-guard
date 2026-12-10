import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from orbitguard_ml.data_generation import make_scenario
from orbitguard_ml.features import extract_features
from orbitguard_ml.detector import detect_anomalies
from orbitguard_ml.evaluation import (
    fit_rule_thresholds, rule_based_detect, compute_metrics,
)

DATA = Path(__file__).resolve().parent.parent / "data"
train = pd.read_csv(DATA / "train_normal.csv")

# (mean, spread) of normal behaviour, copied from the simulator
NORMAL = {
    "position_residual_km": (0.10, 0.03),
    "velocity_residual_kms": (0.0001, 0.00003),
    "position_uncertainty_km": (0.20, 0.02),
    "time_since_last_obs_s": (60.0, 3.0),
    "orbital_deviation_km": (0.50, 0.15),
}


def make_subtle_scenario(sid, rng, n_steps=200, length=40):
    """Normal scenario where, for `length` steps, EVERY feature is
    pushed to about 1.8-2.5 spreads above its mean. Each value alone
    stays inside the normal range; the combination is rare."""
    df = make_scenario(sid, "normal", rng, n_steps)
    start = int(rng.integers(80, 140))
    for col, (mean, sd) in NORMAL.items():
        z = rng.uniform(1.8, 2.5, length)
        df.iloc[start:start + length, df.columns.get_loc(col)] = mean + z * sd
    df["residual_growth_5step_km"] = df["position_residual_km"].diff(5).fillna(0.0)
    df.iloc[start:start + length, df.columns.get_loc("is_anomaly")] = 1
    df["scenario_type"] = "subtle_combined"
    return df


rng = np.random.default_rng(777)
frames = [make_scenario(f"SUBTLE_N{i:03d}", "normal", rng) for i in range(20)]
frames += [make_subtle_scenario(f"SUBTLE_A{i:03d}", rng) for i in range(20)]
ev = pd.concat(frames, ignore_index=True)

assert set(train.scenario_id).isdisjoint(set(ev.scenario_id))
y_true = ev["is_anomaly"].astype(int)  # scoring only

if_pred = detect_anomalies(ev)["is_anomaly"].astype(int)
thresholds = fit_rule_thresholds(extract_features(train))
rule_pred = rule_based_detect(extract_features(ev), thresholds).astype(int)

res = {
    "Isolation Forest": compute_metrics(y_true, if_pred),
    "Rule-based": compute_metrics(y_true, rule_pred),
}
print("SIMULATED subtle combined anomalies\n")
print(pd.DataFrame(res).T[["precision", "recall", "f1", "false_positive_rate"]].round(3))
for name, m in res.items():
    print(f"\n{name}: caught {m['tp']} of {m['tp'] + m['fn']} anomalous rows, "
          f"{m['fp']} false alarms")