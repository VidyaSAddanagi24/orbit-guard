import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from orbitguard_ml.features import extract_features, FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

# 1. Load NORMAL training scenarios only
train = pd.read_csv(ROOT / "data" / "train_normal.csv")
X_train = extract_features(train)
fill_values = X_train.median()  # saved so new data is filled the same way

# 2. Train (unsupervised: no labels are given to the model)
model = IsolationForest(
    n_estimators=200,
    contamination=0.01,
    random_state=SEED,
)
model.fit(X_train)

# 3. Save everything the detector needs in one file
bundle = {
    "model": model,
    "feature_columns": FEATURE_COLUMNS,
    "fill_values": fill_values,
    "metadata": {
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "trained_on": "SIMULATED normal tracking data",
        "n_training_rows": len(X_train),
    },
}
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(bundle, ROOT / "models" / "isolation_forest.joblib")

# 4. Quick sanity checks
flagged = (model.predict(X_train) == -1).mean()
scores = model.decision_function(X_train)
print("Training rows:", len(X_train))
print("Share of training rows flagged:", round(float(flagged), 4))
print("Score min / mean / max:", scores.min().round(3), scores.mean().round(3), scores.max().round(3))
print("Saved: models/isolation_forest.joblib")