"""Evaluation helpers and a simple rule-based baseline detector."""

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

RULE_FEATURES = [
    "position_residual_km",
    "position_uncertainty_km",
    "time_since_last_obs_s",
    "orbital_deviation_km",
]


def fit_rule_thresholds(train_features, percentile=99.9):
    """Thresholds come from NORMAL training data only."""
    return train_features[RULE_FEATURES].quantile(percentile / 100)


def rule_based_detect(features, thresholds):
    """Flag a row if ANY rule feature exceeds its threshold."""
    return (features[RULE_FEATURES] > thresholds).any(axis=1)


def compute_metrics(y_true, y_pred):
    """y_true / y_pred: 1 = anomaly, 0 = normal."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }