"""Anomaly detection interface for ORBITGUARD.

Usage:
    from orbitguard_ml.detector import detect_anomalies
    result = detect_anomalies(features_df)

Notes: Isolation Forest is unsupervised. The score ranks how unusual an
observation is; it is NOT a probability, and it does not predict collisions
or identify manoeuvre types.
"""

from pathlib import Path

import joblib
import pandas as pd

from orbitguard_ml.features import extract_features

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "isolation_forest.joblib"
)

_cache = {}  # loaded models are kept here so we only read the file once


def load_model(model_path=None):
    """Load the saved model bundle, with clear errors if it fails."""
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if path in _cache:
        return _cache[path]
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Run scripts/train_model.py first."
        )
    try:
        bundle = joblib.load(path)
    except Exception as e:
        raise RuntimeError(f"Could not load model file {path}: {e}") from e
    for key in ("model", "feature_columns", "fill_values"):
        if key not in bundle:
            raise RuntimeError(f"Model file {path} is missing '{key}'.")
    _cache[path] = bundle
    return bundle


def detect_anomalies(features_df, model_path=None):
    """Return a DataFrame (same index as the input) with:
    - is_anomaly:    True if the observation looks unusual
    - anomaly_score: higher = more unusual (> 0 means flagged)
    """
    bundle = load_model(model_path)
    X = extract_features(features_df, fill_values=bundle["fill_values"])
    X = X[bundle["feature_columns"]]  # same column order as in training

    model = bundle["model"]
    flagged = model.predict(X) == -1
    score = -model.decision_function(X)  # flip: higher = more anomalous

    return pd.DataFrame(
        {"is_anomaly": flagged, "anomaly_score": score},
        index=features_df.index,
    )