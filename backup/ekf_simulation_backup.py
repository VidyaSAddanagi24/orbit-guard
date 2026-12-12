import numpy as np
import pandas as pd

# ==========================================
# 1. EARTH GRAVITY MODEL
# ==========================================

# Earth's gravitational parameter (km^3/s^2)
MU = 398600.4418


def orbital_derivative(state):
    position = state[:3]
    velocity = state[3:]

    radius = np.linalg.norm(position)

    acceleration = -MU * position / radius**3

    return np.concatenate((velocity, acceleration))


# ==========================================
# 2. RUNGE-KUTTA 4 INTEGRATION
# ==========================================

def rk4_step(state, dt):

    k1 = orbital_derivative(state)
    k2 = orbital_derivative(state + 0.5 * dt * k1)
    k3 = orbital_derivative(state + 0.5 * dt * k2)
    k4 = orbital_derivative(state + dt * k3)

    return state + (dt / 6.0) * (
        k1 + 2*k2 + 2*k3 + k4
    )


# ==========================================
# 3. NUMERICAL JACOBIAN
# ==========================================

def calculate_jacobian(state, dt):

    F = np.zeros((6, 6))

    perturbations = [
        1e-3, 1e-3, 1e-3,
        1e-6, 1e-6, 1e-6
    ]

    for i in range(6):

        delta = np.zeros(6)
        delta[i] = perturbations[i]

        state_plus = rk4_step(state + delta, dt)
        state_minus = rk4_step(state - delta, dt)

        F[:, i] = (
            state_plus - state_minus
        ) / (2 * perturbations[i])

    return F


# ==========================================
# 4. EKF MEASUREMENT CORRECTION
# ==========================================

def ekf_measurement_update(X_pred, P_pred, measurement_row):

    # Convert optical angles to radians
    azimuth = np.deg2rad(
        measurement_row["Optical_Azimuth_deg"]
    )

    elevation = np.deg2rad(
        measurement_row["Optical_Elevation_deg"]
    )

    # Measurement vector
    measurement = np.array([
        measurement_row["LiDAR_Range_km"],
        measurement_row["Radar_Radial_Velocity_km_s"],
        azimuth,
        elevation
    ])

    # Extract predicted position and velocity
    x, y, z_pos, vx, vy, vz = X_pred

    r = np.linalg.norm([x, y, z_pos])
    horizontal = np.sqrt(x**2 + y**2)

    if r == 0 or horizontal == 0:
        raise ValueError("Invalid predicted satellite position.")

    # Predicted measurements
    predicted_measurement = np.array([
        r,
        (x*vx + y*vy + z_pos*vz) / r,
        np.arctan2(y, x),
        np.arcsin(np.clip(z_pos / r, -1.0, 1.0))
    ])

    # Measurement Jacobian
    H = np.zeros((4, 6))

    # LiDAR range derivatives
    H[0, 0:3] = [
        x/r, y/r, z_pos/r
    ]

    # Radar radial velocity derivatives
    radial_velocity = predicted_measurement[1]

    H[1, 0:3] = [
        (vx - radial_velocity*x/r) / r,
        (vy - radial_velocity*y/r) / r,
        (vz - radial_velocity*z_pos/r) / r
    ]

    H[1, 3:6] = [
        x/r, y/r, z_pos/r
    ]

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

    # Measurement noise covariance
    angle_noise = np.deg2rad(0.01)

    R = np.diag([
        0.001**2,
        0.001**2,
        angle_noise**2,
        angle_noise**2
    ])

    # Measurement innovation
    innovation = measurement - predicted_measurement

    # Wrap azimuth difference to [-pi, pi]
    innovation[2] = (
        innovation[2] + np.pi
    ) % (2 * np.pi) - np.pi

    # Innovation covariance
    S = H @ P_pred @ H.T + R

    # Kalman gain
    K = np.linalg.solve(S, H @ P_pred).T

    # Correct predicted state
    X_updated = X_pred + K @ innovation

    # Joseph covariance update
    I = np.eye(6)

    P_updated = (
        (I - K @ H) @ P_pred @ (I - K @ H).T
        + K @ R @ K.T
    )

    return X_updated, P_updated


# ==========================================
# 5. LOAD ORBITAL AND SENSOR DATA
# ==========================================

orbital_df = pd.read_csv("orbital_output.csv")
sensor_df = pd.read_csv("sensor_measurements.csv")

orbital_df["Timestamp_UTC"] = pd.to_datetime(
    orbital_df["Timestamp_UTC"], utc=True
)

sensor_df["Timestamp_UTC"] = pd.to_datetime(
    sensor_df["Timestamp_UTC"], utc=True
)

print("\nORBITGUARD EKF INITIALIZATION")
print("--------------------------------")

print("Orbital records:", len(orbital_df))
print("Sensor records:", len(sensor_df))


# ==========================================
# 6. SELECT SATELLITE
# ==========================================

first_satellite = orbital_df["Satellite"].iloc[0]

orbital_sat = orbital_df[
    orbital_df["Satellite"] == first_satellite
].sort_values("Timestamp_UTC").reset_index(drop=True)

sensor_sat = sensor_df[
    sensor_df["Satellite"] == first_satellite
].sort_values("Timestamp_UTC").reset_index(drop=True)

# Verify matching timestamps
if len(orbital_sat) != len(sensor_sat):
    raise ValueError("Orbital and sensor record counts do not match.")

if not orbital_sat["Timestamp_UTC"].equals(
    sensor_sat["Timestamp_UTC"]
):
    raise ValueError("Orbital and sensor timestamps do not match.")

print("Selected satellite:", first_satellite)
print("Records for selected satellite:", len(orbital_sat))


# ==========================================
# 7. INITIAL STATE
# ==========================================

first_record = orbital_sat.iloc[0]

position = np.array([
    first_record["X_km"],
    first_record["Y_km"],
    first_record["Z_km"]
])

velocity = np.array([
    first_record["VX_km_s"],
    first_record["VY_km_s"],
    first_record["VZ_km_s"]
])

# State vector [x, y, z, vx, vy, vz]
X = np.concatenate((position, velocity))

print("\nINITIAL STATE")
print("--------------------------------")
print(X)


# ==========================================
# 8. INITIAL COVARIANCE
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

print("\nINITIAL COVARIANCE")
print("--------------------------------")
print(P)


# ==========================================
# 9. MULTI-STEP EKF PROCESSING
# ==========================================

# Assumed unmodelled acceleration uncertainty
acceleration_noise = 0.00001  # km/s^2

results = []

print("\nSTARTING MULTI-STEP EKF")
print("--------------------------------")

# Process all records after the initial state
for i in range(1, len(orbital_sat)):

    # Calculate actual time interval
    previous_timestamp = orbital_sat.iloc[i-1]["Timestamp_UTC"]
    current_timestamp = orbital_sat.iloc[i]["Timestamp_UTC"]

    dt = (
        current_timestamp - previous_timestamp
    ).total_seconds()

    # --------------------------------------
    # A. GRAVITY-BASED PREDICTION
    # --------------------------------------

    X_pred = rk4_step(X, dt)

    # Numerical Jacobian
    F = calculate_jacobian(X, dt)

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

    # Predict covariance
    P_pred = F @ P @ F.T + Q

    # --------------------------------------
    # B. SENSOR MEASUREMENT CORRECTION
    # --------------------------------------

    measurement_row = sensor_sat.iloc[i]

    X, P = ekf_measurement_update(
        X_pred,
        P_pred,
        measurement_row
    )

    # --------------------------------------
    # C. REFERENCE STATE
    # --------------------------------------

    reference_record = orbital_sat.iloc[i]

    reference_state = np.array([
        reference_record["X_km"],
        reference_record["Y_km"],
        reference_record["Z_km"],
        reference_record["VX_km_s"],
        reference_record["VY_km_s"],
        reference_record["VZ_km_s"]
    ])

    # --------------------------------------
    # D. CALCULATE ESTIMATION ERRORS
    # --------------------------------------

    state_error = X - reference_state

    position_error = np.linalg.norm(
        state_error[:3]
    )

    velocity_error = np.linalg.norm(
        state_error[3:]
    )

    # Store results
    results.append({
        "Timestamp_UTC": current_timestamp,
        "Position_Error_km": position_error,
        "Velocity_Error_km_s": velocity_error
    })

    print(
        f"Update {i:02d}/{len(orbital_sat)-1} | "
        f"Position error: {position_error:.6f} km | "
        f"Velocity error: {velocity_error:.6f} km/s"
    )


# ==========================================
# 10. MULTI-STEP VALIDATION RESULTS
# ==========================================

results_df = pd.DataFrame(results)

average_position_error = results_df[
    "Position_Error_km"
].mean()

average_velocity_error = results_df[
    "Velocity_Error_km_s"
].mean()

maximum_position_error = results_df[
    "Position_Error_km"
].max()

maximum_velocity_error = results_df[
    "Velocity_Error_km_s"
].max()

print("\n========================================")
print("ORBITGUARD EKF VALIDATION RESULTS")
print("========================================")

print("Satellite:", first_satellite)
print("Total orbital records:", len(orbital_sat))
print("Total EKF updates:", len(results_df))

print("\nAverage position error (km):")
print(average_position_error)

print("\nAverage velocity error (km/s):")
print(average_velocity_error)

print("\nMaximum position error (km):")
print(maximum_position_error)

print("\nMaximum velocity error (km/s):")
print(maximum_velocity_error)

print("\nFirst five validation records:")
print(results_df.head())

# Save results
results_df.to_csv(
    "ekf_validation_results.csv",
    index=False
)

print("\nResults saved to: ekf_validation_results.csv")
print("EKF processing completed.")
