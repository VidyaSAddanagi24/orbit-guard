
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_FOLDER = Path(__file__).parent

EKF_FILE = PROJECT_FOLDER / "continuous_ekf_results.csv"
ANOMALY_FILE = PROJECT_FOLDER / "anomaly_results.csv"
CLOSE_APPROACH_FILE = PROJECT_FOLDER / "close_approach_results.csv"

# Demonstration thresholds
POSITION_UNCERTAINTY_LIMIT = 1.0       # km
VELOCITY_UNCERTAINTY_LIMIT = 0.01      # km/s

# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    for file in [EKF_FILE, ANOMALY_FILE, CLOSE_APPROACH_FILE]:
        if not file.exists():
            raise FileNotFoundError(f"Required file not found: {file.name}")

    ekf = pd.read_csv(EKF_FILE)
    anomaly = pd.read_csv(ANOMALY_FILE)
    close_approach = pd.read_csv(CLOSE_APPROACH_FILE)

    return ekf, anomaly, close_approach


# ==========================================
# 3. GET LATEST EKF RECORDS
# ==========================================

def get_latest_ekf(ekf):

    ekf["Timestamp_UTC"] = pd.to_datetime(
        ekf["Timestamp_UTC"], utc=True
    )

    latest = (
        ekf.sort_values("Timestamp_UTC")
        .groupby("Satellite")
        .tail(1)
        .copy()
    )

    return latest


# ==========================================
# 4. GET ANOMALY STATUS
# ==========================================

def get_anomaly_status(anomaly):

    if "Timestamp_UTC" in anomaly.columns:
        anomaly["Timestamp_UTC"] = pd.to_datetime(
            anomaly["Timestamp_UTC"], utc=True
        )

        anomaly = (
            anomaly.sort_values("Timestamp_UTC")
            .groupby("Satellite")
            .tail(1)
        )

    return dict(zip(anomaly["Satellite"], anomaly["Status"]))


# ==========================================
# 5. CHECK CLOSE APPROACH WARNINGS
# ==========================================

def get_close_approach_status(close_approach, satellite_names):

    warning_satellites = set()

    # Find the available separation column
    possible_columns = [
        "Minimum_Separation_km",
        "Min_Separation_km",
        "Minimum_Distance_km",
        "Closest_Approach_km"
    ]

    separation_column = next(
        (column for column in possible_columns
         if column in close_approach.columns),
        None
    )

    if separation_column is None:
        raise ValueError(
            "Could not find minimum separation column in "
            "close_approach_results.csv. Check its column names."
        )

    # Identify the two satellite columns
    possible_satellite_columns = [
        ("Satellite_1", "Satellite_2"),
        ("Satellite_A", "Satellite_B"),
        ("Satellite1", "Satellite2")
    ]

    pair_columns = next(
        (pair for pair in possible_satellite_columns
         if pair[0] in close_approach.columns
         and pair[1] in close_approach.columns),
        None
    )

    if pair_columns is None:
        raise ValueError(
            "Could not identify satellite-pair columns in "
            "close_approach_results.csv. Check its column names."
        )

    first_column, second_column = pair_columns

    for _, row in close_approach.iterrows():

        separation = float(row[separation_column])

        if separation < 10.0:
            warning_satellites.add(row[first_column])
            warning_satellites.add(row[second_column])

    return warning_satellites


# ==========================================
# 6. CALCULATE ACTIVESENSE PRIORITY
# ==========================================

def calculate_priority(position_uncertainty,
                       velocity_uncertainty,
                       anomaly_status,
                       close_approach_warning):

    score = 0

    # Position uncertainty: maximum 30 points
    score += min(
        (position_uncertainty / POSITION_UNCERTAINTY_LIMIT) * 30,
        30
    )

    # Velocity uncertainty: maximum 20 points
    score += min(
        (velocity_uncertainty / VELOCITY_UNCERTAINTY_LIMIT) * 20,
        20
    )

    # Anomaly contribution
    if anomaly_status == "ANOMALY":
        score += 30

    # Close-approach contribution
    if close_approach_warning:
        score += 50

    if score >= 50:
        priority = "HIGH"
    elif score >= 20:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    return round(score, 2), priority


# ==========================================
# 7. RUN ACTIVESENSE SCHEDULER
# ==========================================

def run_scheduler():

    print("\n========================================")
    print("ORBITGUARD - ACTIVESENSE SCHEDULER")
    print("========================================")

    ekf, anomaly, close_approach = load_data()

    latest_ekf = get_latest_ekf(ekf)

    anomaly_status = get_anomaly_status(anomaly)

    satellite_names = latest_ekf["Satellite"].tolist()

    warning_satellites = get_close_approach_status(
        close_approach,
        satellite_names
    )

    results = []

    for _, row in latest_ekf.iterrows():

        satellite = row["Satellite"]

        position_uncertainty = float(
            row["Position_Uncertainty_km"]
        )

        velocity_uncertainty = float(
            row["Velocity_Uncertainty_km_s"]
        )

        status = anomaly_status.get(satellite, "UNKNOWN")

        close_warning = satellite in warning_satellites

        score, priority = calculate_priority(
            position_uncertainty,
            velocity_uncertainty,
            status,
            close_warning
        )

        results.append({
            "Satellite": satellite,
            "Position_Uncertainty_km": position_uncertainty,
            "Velocity_Uncertainty_km_s": velocity_uncertainty,
            "Anomaly_Status": status,
            "Close_Approach_Warning": close_warning,
            "Priority_Score": score,
            "Priority": priority
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Priority_Score",
        ascending=False
    ).reset_index(drop=True)

    results_df.insert(
        0, "Rank", range(1, len(results_df) + 1)
    )

    output_file = PROJECT_FOLDER / "activesense_schedule.csv"

    results_df.to_csv(output_file, index=False)

    print("\nOBSERVATION PRIORITY RANKING")
    print("----------------------------------------")

    print(results_df.to_string(index=False))

    print("\n----------------------------------------")
    print("Total satellites scheduled:", len(results_df))
    print("Schedule saved to:", output_file)
    print("========================================")


if __name__ == "__main__":
    run_scheduler()
