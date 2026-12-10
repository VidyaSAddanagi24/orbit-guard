"""Feature extraction for ORBITGUARD anomaly detection.
Only tracking-system features reach the model, never ground truth."""

import numpy as np
import pandas as pd

# Model inputs. Units are in the names: km, km/s, seconds.
FEATURE_COLUMNS = [
    "position_residual_km",
    "velocity_residual_kms",
    "position_uncertainty_km",
    "residual_growth_5step_km",
    "time_since_last_obs_s",
    "orbital_deviation_km",
]

# Hidden simulation truth: must NEVER be a model input
FORBIDDEN_COLUMNS = ["is_anomaly", "scenario_type"]

# Only residual growth may be negative (a shrinking residual)
NON_NEGATIVE = [c for c in FEATURE_COLUMNS if c != "residual_growth_5step_km"]


def extract_features(df, fill_values=None):
    """Return a clean table containing only FEATURE_COLUMNS."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Selecting only FEATURE_COLUMNS drops labels and IDs automatically
    features = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)

    for col in NON_NEGATIVE:
        if (features[col] < 0).any():
            raise ValueError(f"Invalid negative values in '{col}'.")

    # Fill gaps with given values, or this table's medians if none given
    if fill_values is None:
        fill_values = features.median()
    features = features.fillna(fill_values)

    if features.isna().any().any():
        raise ValueError("Some missing values could not be filled.")
    return features