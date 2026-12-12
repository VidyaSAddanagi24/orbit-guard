import pandas as pd
import numpy as np

# ==========================================
# ORBITGUARD - PERSON 2
# SENSOR MEASUREMENT SIMULATION
# ==========================================

# STEP 1: LOAD ORBITAL DATA

df = pd.read_csv("orbital_output.csv")

print("ORBITGUARD - SENSOR SIMULATION")
print("--------------------------------")
print("Orbital records:", len(df))
print("Satellites:", df["Satellite"].nunique())

np.random.seed(42)

# STEP 2: SENSOR NOISE SETTINGS

RADAR_RANGE_NOISE_KM = 0.05
RADAR_VELOCITY_NOISE_KM_S = 0.001
LIDAR_RANGE_NOISE_KM = 0.001
OPTICAL_ANGLE_NOISE_DEG = 0.01

# STEP 3: SENSOR SIMULATION

radar_range = []
radar_velocity = []
lidar_range = []
optical_azimuth = []
optical_elevation = []

for _, row in df.iterrows():

    satellite_position = np.array([
        row["X_km"],
        row["Y_km"],
        row["Z_km"]
    ])

    satellite_velocity = np.array([
        row["VX_km_s"],
        row["VY_km_s"],
        row["VZ_km_s"]
    ])

    # Simplified virtual reference at Earth's centre
    true_range = np.linalg.norm(satellite_position)

    line_of_sight = satellite_position / true_range

    true_radial_velocity = np.dot(
        satellite_velocity, line_of_sight
    )

    # Simplified direction angles in TEME coordinates
    x, y, z = line_of_sight

    true_azimuth = np.degrees(
        np.arctan2(y, x)
    ) % 360

    true_elevation = np.degrees(
        np.arcsin(np.clip(z, -1, 1))
    )

    # RADAR
    radar_range.append(
        true_range + np.random.normal(
            0, RADAR_RANGE_NOISE_KM
        )
    )

    radar_velocity.append(
        true_radial_velocity + np.random.normal(
            0, RADAR_VELOCITY_NOISE_KM_S
        )
    )

    # LIDAR
    lidar_range.append(
        true_range + np.random.normal(
            0, LIDAR_RANGE_NOISE_KM
        )
    )

    # OPTICAL
    optical_azimuth.append(
        (true_azimuth + np.random.normal(
            0, OPTICAL_ANGLE_NOISE_DEG
        )) % 360
    )

    optical_elevation.append(
        true_elevation + np.random.normal(
            0, OPTICAL_ANGLE_NOISE_DEG
        )
    )


# STEP 4: ADD MEASUREMENTS

df["Radar_Range_km"] = radar_range
df["Radar_Radial_Velocity_km_s"] = radar_velocity
df["LiDAR_Range_km"] = lidar_range
df["Optical_Azimuth_deg"] = optical_azimuth
df["Optical_Elevation_deg"] = optical_elevation


# STEP 5: SAVE OUTPUT

output_file = "sensor_measurements.csv"

df.to_csv(output_file, index=False)

print("\nSENSOR SIMULATION COMPLETED")
print("Total measurements:", len(df))
print("Satellites:", df["Satellite"].nunique())

print("\nFIRST FIVE MEASUREMENTS")

print(df[[
    "Satellite",
    "Radar_Range_km",
    "Radar_Radial_Velocity_km_s",
    "LiDAR_Range_km",
    "Optical_Azimuth_deg",
    "Optical_Elevation_deg"
]].head())

print("\nMissing measurement values:")
print(df[[
    "Radar_Range_km",
    "Radar_Radial_Velocity_km_s",
    "LiDAR_Range_km",
    "Optical_Azimuth_deg",
    "Optical_Elevation_deg"
]].isnull().sum())

print("\nOutput saved to:", output_file)
