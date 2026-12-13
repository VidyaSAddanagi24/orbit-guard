
import numpy as np

from orbitguard.config import ANOMALY_THRESHOLD_SIGMA


def detect_anomaly(
    predicted_position_km,
    observed_position_km,
    position_sigma_km,
    threshold=ANOMALY_THRESHOLD_SIGMA
):

    predicted = np.asarray(predicted_position_km, dtype=float)
    observed = np.asarray(observed_position_km, dtype=float)

    sigma = np.asarray(position_sigma_km, dtype=float)
    sigma = np.maximum(sigma, 1e-9)

    residual = observed - predicted

    normalized_residual = np.linalg.norm(residual / sigma)

    detected = normalized_residual > threshold

    return {
        "detected": bool(detected),
        "status": (
            "ANOMALY DETECTED"
            if detected else "NORMAL"
        ),
        "residual_distance_km": float(
            np.linalg.norm(residual)
        ),
        "normalized_residual": float(
            normalized_residual
        ),
        "threshold": float(threshold),
        "explanation": (
            "Observed position differs significantly "
            "from the predicted position."
            if detected else
            "Observed position is within the configured threshold."
        )
    }
