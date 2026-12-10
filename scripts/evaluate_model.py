import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from orbitguard_ml.features import extract_features
from orbitguard_ml.detector import detect_anomalies
from orbitguard_ml.evaluation import (
    fit_rule_thresholds, rule_based_detect, compute_metrics,
)

DATA = Path(__file__).resolve().parent.parent / "data"
train = pd.read_csv(DATA / "train_normal.csv")
evaluation = pd.read_csv(DATA / "eval_scenarios.csv")

# Safety check: no scenario appears in both files
assert set(train.scenario_id).isdisjoint(set(evaluation.scenario_id))

y_true = evaluation["is_anomaly"].astype(int)  # ground truth: scoring only

# Isolation Forest
if_pred = detect_anomalies(evaluation)["is_anomaly"].astype(int)

# Rule-based baseline
thresholds = fit_rule_thresholds(extract_features(train))
rule_pred = rule_based_detect(extract_features(evaluation), thresholds).astype(int)

results = {
    "Isolation Forest": compute_metrics(y_true, if_pred),
    "Rule-based": compute_metrics(y_true, rule_pred),
}

print("SIMULATED data results (held-out evaluation scenarios)\n")
table = pd.DataFrame(results).T[["precision", "recall", "f1", "false_positive_rate"]]
print(table.round(3))
for name, m in results.items():
    print(f"\n{name} confusion matrix (rows = truth, cols = predicted)")
    print(pd.DataFrame(
        [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
        index=["truth normal", "truth anomaly"],
        columns=["pred normal", "pred anomaly"],
    ))

# Recall by anomaly type
anom = evaluation["is_anomaly"] == 1
by_type = pd.DataFrame({
    "type": evaluation.loc[anom, "scenario_type"],
    "Isolation Forest": if_pred[anom],
    "Rule-based": rule_pred[anom],
}).groupby("type").mean()
print("\nRecall by anomaly type")
print(by_type.round(3))