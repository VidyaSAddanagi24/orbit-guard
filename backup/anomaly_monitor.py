import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_FOLDER = Path(__file__).parent

INPUT_FILE = PROJECT_FOLDER / "continuous_ekf_results.csv"
OUTPUT_FILE = PROJECT_FOLDER / "anomaly_results.csv"

# Demonstration thresholds
POSITION_ERROR_THRESHOLD_KM = 5.0
VELOCITY_ERROR_THRESHOLD_KM_S = 0.02

POSITION_UNCERTAINTY_THRESHOLD_KM = 5.0
VELOCITY_UNCERTAINTY_THRESHOLD_KM_S = 0.02

# ==========================================
# 2. LOAD EKF RESULTS
# ==========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "continuous_ekf_results.csv not found. "
        "Run the continuous EKF first."
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Timestamp_UTC",
    "Satellite",
    "Position_Error_km",
    "Velocity_Error_km_s",
    "Position_Uncertainty_km",
    "Velocity_Uncertainty_km_s"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing column: {column}. "
            "Check that the updated continuous EKF is being used."
        )

df["Timestamp_UTC"] = pd.to_datetime(
    df["Timestamp_UTC"], utc=True
)

# ==========================================
# 3. DETECT ANOMALIES
# ==========================================

results = []

for satellite, group in df.groupby("Satellite"):

    group = group.sort_values("Timestamp_UTC")

    for _, row in group.iterrows():

        reasons = []

        position_error = row["Position_Error_km"]
        velocity_error = row["Velocity_Error_km_s"]

        position_uncertainty = row["Position_Uncertainty_km"]
        velocity_uncertainty = row["Velocity_Uncertainty_km_s"]

        if (
            pd.notna(position_error)
            and position_error > POSITION_ERROR_THRESHOLD_KM
        ):
            reasons.append("High position estimation error")

        if (
            pd.notna(velocity_error)
            and velocity_error > VELOCITY_ERROR_THRESHOLD_KM_S
        ):
            reasons.append("High velocity estimation error")

        if (
            pd.notna(position_uncertainty)
            and position_uncertainty > POSITION_UNCERTAINTY_THRESHOLD_KM
        ):
            reasons.append("High position uncertainty")

        if (
            pd.notna(velocity_uncertainty)
            and velocity_uncertainty > VELOCITY_UNCERTAINTY_THRESHOLD_KM_S
        ):
            reasons.append("High velocity uncertainty")

        status = "ANOMALY" if reasons else "NORMAL"

        results.append({
            "Timestamp_UTC": row["Timestamp_UTC"],
            "Satellite": satellite,
            "Position_Error_km": position_error,
            "Velocity_Error_km_s": velocity_error,
            "Position_Uncertainty_km": position_uncertainty,
            "Velocity_Uncertainty_km_s": velocity_uncertainty,
            "Status": status,
            "Anomaly_Reason": "; ".join(reasons) if reasons else "None"
        })

# ==========================================
# 4. SAVE AND DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(OUTPUT_FILE, index=False)

anomaly_count = (
    results_df["Status"] == "ANOMALY"
).sum()

normal_count = (
    results_df["Status"] == "NORMAL"
).sum()

print("\n========================================")
print("ORBITGUARD ANOMALY MONITORING")
print("========================================")

print("Total records analysed:", len(results_df))
print("Normal records:", normal_count)
print("Anomalous records:", anomaly_count)

print("\nANOMALY RECORDS")
print("----------------------------------------")

anomalies = results_df[
    results_df["Status"] == "ANOMALY"
]

if anomalies.empty:
    print("No anomalies detected.")
else:
    print(
        anomalies[
            [
                "Timestamp_UTC",
                "Satellite",
                "Status",
                "Anomaly_Reason"
            ]
        ].to_string(index=False)
    )

print("\nResults saved to:", OUTPUT_FILE)

print("========================================")
