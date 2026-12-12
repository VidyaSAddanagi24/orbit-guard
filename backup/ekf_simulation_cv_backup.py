import numpy as np
import pandas as pd

# ==========================================
# ORBITGUARD - PERSON 3
# EXTENDED KALMAN FILTER
# ==========================================

# Load existing data

orbital_df = pd.read_csv("orbital_output.csv")
sensor_df = pd.read_csv("sensor_measurements.csv")

# Sampling interval: 60 seconds

dt = 60.0

# State transition matrix

F = np.array([
    [1, 0, 0, dt, 0, 0],
    [0, 1, 0, 0, dt, 0],
    [0, 0, 1, 0, 0, dt],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1]
])

print("ORBITGUARD EKF INITIALIZATION")
print("--------------------------------")

print("Orbital records:", len(orbital_df))
print("Sensor records:", len(sensor_df))
print("Sampling interval:", dt, "seconds")

print("\nState Transition Matrix (F):")
print(F)

# ==========================================
# INITIAL STATE
# ==========================================

# Select the first satellite's first record
first_satellite = orbital_df["Satellite"].iloc[0]
first_record = orbital_df[
    orbital_df["Satellite"] == first_satellite
].iloc[0]

# Initial position (km)
position = np.array([
    first_record["X_km"],
    first_record["Y_km"],
    first_record["Z_km"]
])

# Initial velocity (km/s)
velocity = np.array([
    first_record["VX_km_s"],
    first_record["VY_km_s"],
    first_record["VZ_km_s"]
])

# Combine position and velocity into one state vector
X = np.concatenate((position, velocity))

print("\nINITIAL SATELLITE STATE")
print("-----------------------")
print("Satellite:", first_satellite)
print("State vector [x, y, z, vx, vy, vz]:")
print(X)

# ==========================================
# INITIAL COVARIANCE MATRIX (P)
# ==========================================

position_uncertainty = 1.0       # km
velocity_uncertainty = 0.01      # km/s

P = np.diag([
    position_uncertainty**2,
    position_uncertainty**2,
    position_uncertainty**2,
    velocity_uncertainty**2,
    velocity_uncertainty**2,
    velocity_uncertainty**2
])

print("\nINITIAL COVARIANCE MATRIX (P)")
print("-----------------------------")
print(P)

# ==========================================
# EKF PREDICTION
# ==========================================

# Assumed acceleration noise (km/s^2)
acceleration_noise = 0.001

# Process noise matrix
G = np.array([
    [0.5 * dt**2, 0, 0],
    [0, 0.5 * dt**2, 0],
    [0, 0, 0.5 * dt**2],
    [dt, 0, 0],
    [0, dt, 0],
    [0, 0, dt]
])

Q = (acceleration_noise**2) * (G @ G.T)

# Predict state
X_pred = F @ X

# Predict covariance
P_pred = F @ P @ F.T + Q

print("\nEKF PREDICTION")
print("-----------------------------")
print("Predicted state:")
print(X_pred)

print("\nPredicted covariance:")
print(P_pred)

# ==========================================
# EKF MEASUREMENT CORRECTION
# ==========================================

# Get the second timestamp for the selected satellite
orbital_sat = orbital_df[
    orbital_df["Satellite"] == first_satellite
].sort_values("Timestamp_UTC").reset_index(drop=True)

sensor_sat = sensor_df[
    sensor_df["Satellite"] == first_satellite
].sort_values("Timestamp_UTC").reset_index(drop=True)

next_timestamp = orbital_sat.iloc[1]["Timestamp_UTC"]

# Find measurements corresponding to the predicted timestamp
measurement_row = sensor_sat[
    sensor_sat["Timestamp_UTC"] == next_timestamp
].iloc[0]

# Convert optical angles from degrees to radians
azimuth = np.deg2rad(measurement_row["Optical_Azimuth_deg"])
elevation = np.deg2rad(measurement_row["Optical_Elevation_deg"])

# Measurement vector:
# [LiDAR range, radar radial velocity, azimuth, elevation]
z = np.array([
    measurement_row["LiDAR_Range_km"],
    measurement_row["Radar_Radial_Velocity_km_s"],
    azimuth,
    elevation
])

# Extract predicted position and velocity
x, y, z_pos, vx, vy, vz = X_pred

r = np.sqrt(x**2 + y**2 + z_pos**2)
horizontal = np.sqrt(x**2 + y**2)

# Predicted measurements from the EKF state
predicted_measurement = np.array([
    r,
    (x*vx + y*vy + z_pos*vz) / r,
    np.arctan2(y, x),
    np.arcsin(z_pos / r)
])

# Measurement Jacobian H
H = np.zeros((4, 6))

# LiDAR range derivatives
H[0, 0:3] = [x/r, y/r, z_pos/r]

# Radar radial velocity derivatives
radial_velocity = predicted_measurement[1]
H[1, 0:3] = [
    (vx - radial_velocity*x/r) / r,
    (vy - radial_velocity*y/r) / r,
    (vz - radial_velocity*z_pos/r) / r
]
H[1, 3:6] = [x/r, y/r, z_pos/r]

# Optical azimuth derivatives
H[2, 0:3] = [
    -y / horizontal**2,
    x / horizontal**2,
    0
]

# Optical elevation derivatives
H[3, 0:3] = [
    -x*z_pos / (r**2 * horizontal),
    -y*z_pos / (r**2 * horizontal),
    horizontal / r**2
]

# Measurement noise covariance R
angle_noise = np.deg2rad(0.01)

R = np.diag([
    0.001**2,       # LiDAR range variance (km^2)
    0.001**2,       # Radar velocity variance ((km/s)^2)
    angle_noise**2, # Azimuth variance (rad^2)
    angle_noise**2  # Elevation variance (rad^2)
])

# Calculate measurement innovation
innovation = z - predicted_measurement

# Wrap azimuth difference to [-pi, pi]
innovation[2] = (
    innovation[2] + np.pi
) % (2 * np.pi) - np.pi

# Innovation covariance
S = H @ P_pred @ H.T + R

# Kalman gain
K = np.linalg.solve(S, H @ P_pred).T

# Correct the predicted state
X_updated = X_pred + K @ innovation

# Update covariance using Joseph form
I = np.eye(6)
P_updated = (
    (I - K @ H) @ P_pred @ (I - K @ H).T
    + K @ R @ K.T
)

print("\nEKF MEASUREMENT CORRECTION")
print("-----------------------------")
print("Measurement timestamp:", next_timestamp)
print("Actual simulated measurements:")
print(z)

print("\nPredicted measurements:")
print(predicted_measurement)

print("\nMeasurement innovation:")
print(innovation)

print("\nCorrected state:")
print(X_updated)

print("\nUpdated covariance:")
print(P_updated)

# ==========================================
# EKF STATE VALIDATION
# ==========================================

reference_record = orbital_sat.iloc[1]

reference_state = np.array([
    reference_record["X_km"],
    reference_record["Y_km"],
    reference_record["Z_km"],
    reference_record["VX_km_s"],
    reference_record["VY_km_s"],
    reference_record["VZ_km_s"]
])

state_error = X_updated - reference_state

print("\nEKF STATE VALIDATION")
print("-----------------------------")
print("Reference state:")
print(reference_state)

print("\nEKF corrected state:")
print(X_updated)

print("\nState estimation error:")
print(state_error)

print("\nPosition error magnitude (km):")
print(np.linalg.norm(state_error[:3]))

print("\nVelocity error magnitude (km/s):")
print(np.linalg.norm(state_error[3:]))
