import numpy as np
import pandas as pd
from itertools import combinations
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_FOLDER = Path(__file__).parent

INPUT_FILE = PROJECT_FOLDER / "orbital_output.csv"
OUTPUT_FILE = PROJECT_FOLDER / "close_approach_results.csv"

# Screening distance for a close-approach warning
CLOSE_APPROACH_THRESHOLD_KM = 10.0

# ==========================================
# 2. LOAD ORBITAL DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Timestamp_UTC",
    "Satellite",
    "X_km", "Y_km", "Z_km",
    "VX_km_s", "VY_km_s", "VZ_km_s"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df["Timestamp_UTC"] = pd.to_datetime(
    df["Timestamp_UTC"], utc=True
)

df = df.sort_values(["Satellite", "Timestamp_UTC"])

satellites = sorted(df["Satellite"].unique())

print("\n========================================")
print("ORBITGUARD CLOSE-APPROACH ANALYSIS")
print("========================================")

print("Satellites:", len(satellites))
print("Satellite pairs:", len(list(combinations(satellites, 2))))

# ==========================================
# 3. CALCULATE CLOSEST APPROACH
# ==========================================

results = []

for satellite_a, satellite_b in combinations(satellites, 2):

    data_a = df[df["Satellite"] == satellite_a].copy()
    data_b = df[df["Satellite"] == satellite_b].copy()

    # Match both satellites at the same timestamps
    merged = pd.merge(
        data_a,
        data_b,
        on="Timestamp_UTC",
        suffixes=("_A", "_B")
    )

    merged = merged.sort_values("Timestamp_UTC")

    if len(merged) < 2:
        print(
            f"Skipping {satellite_a} and {satellite_b}: "
            "insufficient matching timestamps."
        )
        continue

    best_distance = float("inf")
    best_time = None
    best_relative_speed = None

    # Examine every interval between consecutive records
    for i in range(len(merged) - 1):

        row = merged.iloc[i]
        next_row = merged.iloc[i + 1]

        time_start = row["Timestamp_UTC"]
        time_end = next_row["Timestamp_UTC"]

        dt = (time_end - time_start).total_seconds()

        if dt <= 0:
            continue

        position_a = row[
            ["X_km_A", "Y_km_A", "Z_km_A"]
        ].to_numpy(dtype=float)

        position_b = row[
            ["X_km_B", "Y_km_B", "Z_km_B"]
        ].to_numpy(dtype=float)

        velocity_a = row[
            ["VX_km_s_A", "VY_km_s_A", "VZ_km_s_A"]
        ].to_numpy(dtype=float)

        velocity_b = row[
            ["VX_km_s_B", "VY_km_s_B", "VZ_km_s_B"]
        ].to_numpy(dtype=float)

        # Relative position and velocity
        relative_position = position_b - position_a
        relative_velocity = velocity_b - velocity_a

        speed_squared = np.dot(
            relative_velocity, relative_velocity
        )

        # Estimate time of closest approach in this interval
        if speed_squared > 0:
            t_closest = -np.dot(
                relative_position, relative_velocity
            ) / speed_squared
        else:
            t_closest = 0.0

        # Restrict closest approach to this interval
        t_closest = np.clip(t_closest, 0.0, dt)

        # Linear relative-motion estimate
        closest_position = (
            relative_position + relative_velocity * t_closest
        )

        distance = np.linalg.norm(closest_position)

        if distance < best_distance:
            best_distance = distance

            best_time = (
                time_start
                + pd.to_timedelta(t_closest, unit="s")
            )

            best_relative_speed = np.sqrt(speed_squared)

    if best_time is None:
        continue

    warning = (
        "CLOSE APPROACH"
        if best_distance < CLOSE_APPROACH_THRESHOLD_KM
        else "NORMAL"
    )

    results.append({
        "Satellite_A": satellite_a,
        "Satellite_B": satellite_b,
        "Minimum_Separation_km": best_distance,
        "Closest_Approach_UTC": best_time,
        "Relative_Speed_km_s": best_relative_speed,
        "Warning": warning
    })

# ==========================================
# 4. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise RuntimeError(
        "No satellite pairs could be analysed."
    )

results_df = results_df.sort_values(
    "Minimum_Separation_km"
)

print("\nCLOSE-APPROACH RESULTS")
print("----------------------------------------")

for _, row in results_df.iterrows():

    print(f"\nSatellite A: {row['Satellite_A']}")
    print(f"Satellite B: {row['Satellite_B']}")

    print(
        "Minimum separation:",
        f"{row['Minimum_Separation_km']:.3f} km"
    )

    print(
        "Closest approach UTC:",
        row["Closest_Approach_UTC"]
    )

    print(
        "Relative speed:",
        f"{row['Relative_Speed_km_s']:.6f} km/s"
    )

    print("Status:", row["Warning"])

# ==========================================
# 5. SAVE RESULTS
# ==========================================

results_df.to_csv(OUTPUT_FILE, index=False)

print("\n========================================")
print("CLOSE-APPROACH ANALYSIS COMPLETED")
print("========================================")

print("Total pairs analysed:", len(results_df))

print(
    "Pairs below screening threshold:",
    (results_df["Warning"] == "CLOSE APPROACH").sum()
)

print("Results saved to:", OUTPUT_FILE)
