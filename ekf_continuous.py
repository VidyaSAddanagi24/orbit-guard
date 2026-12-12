
import numpy as np
import pandas as pd
import time
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path
from sgp4.api import Satrec, jday


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_FOLDER = Path(__file__).parent

UPDATE_INTERVAL = 60
TLE_REFRESH_INTERVAL = 1800

ORBITAL_FILE = PROJECT_FOLDER / "orbital_output.csv"
CSV_FILE = PROJECT_FOLDER / "continuous_ekf_results.csv"

ACCELERATION_NOISE = 0.00001
MU = 398600.4418


# ==========================================
# 2. EARTH GRAVITY MODEL
# ==========================================

def orbital_derivative(state):

    position = state[:3]
    velocity = state[3:]

    radius = np.linalg.norm(position)

    if radius == 0:
        raise ValueError("Invalid orbital position.")

    acceleration = -MU * position / radius**3

    return np.concatenate((velocity, acceleration))


# ==========================================
# 3. RUNGE-KUTTA 4 INTEGRATION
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
# 4. NUMERICAL JACOBIAN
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
# 5. GET ALL SATELLITE NAMES
# ==========================================

def get_satellite_names():

    if not ORBITAL_FILE.exists():
        raise FileNotFoundError("orbital_output.csv not found.")

    orbital_data = pd.read_csv(ORBITAL_FILE)

    if "Satellite" not in orbital_data.columns:
        raise ValueError("Satellite column missing from orbital CSV.")

    names = sorted(
        orbital_data["Satellite"].dropna().unique().tolist()
    )

    if not names:
        raise ValueError("No satellites found in orbital CSV.")

    return names


# ==========================================
# 6. LOAD TLE DATA FOR ALL SATELLITES
# ==========================================

def load_all_satellites(satellite_names):

    tle_file = PROJECT_FOLDER / "tle_data.txt"

    if not tle_file.exists():
        raise FileNotFoundError("tle_data.txt not found.")

    with open(tle_file, "r") as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    if len(lines) % 3 != 0:
        raise ValueError("Invalid TLE file structure.")

    tle_records = {}

    for i in range(0, len(lines), 3):

        name = lines[i]
        line1 = lines[i + 1]
        line2 = lines[i + 2]

        tle_records[name] = Satrec.twoline2rv(
            line1, line2
        )

    satellites = {}

    for name in satellite_names:

        if name not in tle_records:
            raise ValueError(
                f"TLE not found for satellite: {name}"
            )

        satellites[name] = tle_records[name]

    return satellites


# ==========================================
# 7. AUTOMATIC TLE REFRESH
# ==========================================

def refresh_all_tles(satellite_names, current_satellites):

    tle_file = PROJECT_FOLDER / "tle_data.txt"
    updater_file = PROJECT_FOLDER / "update_tle.py"

    print("\nAttempting automatic TLE refresh...")

    try:

        if not updater_file.exists():
            raise FileNotFoundError("update_tle.py not found.")

        previous_modified_time = tle_file.stat().st_mtime_ns

        result = subprocess.run(
            [sys.executable, str(updater_file)],
            cwd=PROJECT_FOLDER,
            capture_output=True,
            text=True,
            timeout=120
        )

        new_modified_time = tle_file.stat().st_mtime_ns

        if (
            result.returncode == 0
            and new_modified_time != previous_modified_time
        ):

            new_satellites = load_all_satellites(
                satellite_names
            )

            print("TLE refresh successful for all satellites.")

            return new_satellites, True

        print("TLE refresh unsuccessful.")
        print("Continuing with previous TLE data.")

        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print(result.stderr)

        return current_satellites, False

    except Exception as error:

        print("TLE refresh failed:", error)
        print("Continuing with previous TLE data.")

        return current_satellites, False


# ==========================================
# 8. SGP4 ORBITAL PROPAGATION
# ==========================================

def get_orbital_state(satellite, current_time):

    jd, fr = jday(
        current_time.year,
        current_time.month,
        current_time.day,
        current_time.hour,
        current_time.minute,
        current_time.second
        + current_time.microsecond / 1_000_000
    )

    error_code, position, velocity = satellite.sgp4(jd, fr)

    if error_code != 0:

        raise RuntimeError(
            f"SGP4 propagation failed. Error code: {error_code}"
        )

    return np.concatenate((
        np.array(position),
        np.array(velocity)
    ))


# ==========================================
# 9. SIMULATED SENSOR MEASUREMENTS
# ==========================================

def generate_sensor_measurements(true_state, rng):

    position = true_state[:3]
    velocity = true_state[3:]

    true_range = np.linalg.norm(position)

    line_of_sight = position / true_range

    true_radial_velocity = np.dot(
        velocity,
        line_of_sight
    )

    true_azimuth = np.degrees(
        np.arctan2(position[1], position[0])
    )

    true_elevation = np.degrees(
        np.arcsin(position[2] / true_range)
    )

    return {

        "LiDAR_Range_km":
            true_range + rng.normal(0, 0.001),

        "Radar_Radial_Velocity_km_s":
            true_radial_velocity + rng.normal(0, 0.001),

        "Optical_Azimuth_deg":
            true_azimuth + rng.normal(0, 0.01),

        "Optical_Elevation_deg":
            true_elevation + rng.normal(0, 0.01)
    }


# ==========================================
# 10. EKF MEASUREMENT CORRECTION
# ==========================================

def ekf_measurement_update(X_pred, P_pred, measurement_row):

    azimuth = np.deg2rad(
        measurement_row["Optical_Azimuth_deg"]
    )

    elevation = np.deg2rad(
        measurement_row["Optical_Elevation_deg"]
    )

    measurement = np.array([

        measurement_row["LiDAR_Range_km"],

        measurement_row["Radar_Radial_Velocity_km_s"],

        azimuth,

        elevation
    ])

    x, y, z_pos, vx, vy, vz = X_pred

    r = np.linalg.norm([x, y, z_pos])

    horizontal = np.sqrt(x**2 + y**2)

    if r == 0 or horizontal == 0:
        raise ValueError("Invalid predicted position.")

    predicted_measurement = np.array([

        r,

        (x*vx + y*vy + z_pos*vz) / r,

        np.arctan2(y, x),

        np.arcsin(
            np.clip(z_pos / r, -1.0, 1.0)
        )
    ])

    H = np.zeros((4, 6))

    H[0, 0:3] = [
        x/r,
        y/r,
        z_pos/r
    ]

    radial_velocity = predicted_measurement[1]

    H[1, 0:3] = [

        (vx - radial_velocity*x/r) / r,

        (vy - radial_velocity*y/r) / r,

        (vz - radial_velocity*z_pos/r) / r
    ]

    H[1, 3:6] = [
        x/r,
        y/r,
        z_pos/r
    ]

    H[2, 0:3] = [
        -y / horizontal**2,
        x / horizontal**2,
        0
    ]

    H[3, 0:3] = [

        -x*z_pos / (r**2 * horizontal),

        -y*z_pos / (r**2 * horizontal),

        horizontal / r**2
    ]

    angle_noise = np.deg2rad(0.01)

    R = np.diag([

        0.001**2,
        0.001**2,
        angle_noise**2,
        angle_noise**2
    ])

    innovation = measurement - predicted_measurement

    innovation[2] = (
        innovation[2] + np.pi
    ) % (2 * np.pi) - np.pi

    S = H @ P_pred @ H.T + R

    K = np.linalg.solve(
        S,
        H @ P_pred
    ).T

    X_updated = X_pred + K @ innovation

    I = np.eye(6)

    P_updated = (
        (I - K @ H) @ P_pred @ (I - K @ H).T
        + K @ R @ K.T
    )

    return X_updated, P_updated


# ==========================================
# 11. INITIALIZE INDEPENDENT EKF
# ==========================================

def initialize_ekf(initial_state):

    X = initial_state.copy()

    position_uncertainty = 1.0
    velocity_uncertainty = 0.01

    P = np.diag([

        position_uncertainty**2,
        position_uncertainty**2,
        position_uncertainty**2,

        velocity_uncertainty**2,
        velocity_uncertainty**2,
        velocity_uncertainty**2
    ])

    return X, P


# ==========================================
# 12. EKF PREDICTION
# ==========================================

def ekf_prediction(X, P, dt):

    X_pred = rk4_step(X, dt)

    F = calculate_jacobian(X, dt)

    G = np.array([

        [0.5 * dt**2, 0, 0],
        [0, 0.5 * dt**2, 0],
        [0, 0, 0.5 * dt**2],

        [dt, 0, 0],
        [0, dt, 0],
        [0, 0, dt]
    ])

    Q = (
        ACCELERATION_NOISE**2
    ) * (G @ G.T)

    P_pred = F @ P @ F.T + Q

    return X_pred, P_pred


# ==========================================
# 13. SAVE CONTINUOUS RESULTS TO CSV
# ==========================================

def save_continuous_results(records):

    results_df = pd.DataFrame(records)

    if CSV_FILE.exists() and CSV_FILE.stat().st_size > 0:

        old_df = pd.read_csv(CSV_FILE)

        new_columns = list(results_df.columns)

        if list(old_df.columns) != new_columns:

            old_df = old_df.reindex(
                columns=new_columns
            )

            old_df.to_csv(
                CSV_FILE,
                index=False
            )

    file_exists = (
        CSV_FILE.exists()
        and CSV_FILE.stat().st_size > 0
    )

    results_df.to_csv(
        CSV_FILE,
        mode="a",
        header=not file_exists,
        index=False
    )


# ==========================================
# 14. CONTINUOUS MULTI-SATELLITE TRACKING
# ==========================================

def run_continuous_tracking():

    satellite_names = get_satellite_names()

    satellites = load_all_satellites(
        satellite_names
    )

    rng = np.random.default_rng(42)

    # Each satellite gets its own EKF state and covariance.

    filters = {}

    previous_time = datetime.now(timezone.utc)

    for name in satellite_names:

        true_state = get_orbital_state(
            satellites[name],
            previous_time
        )

        X, P = initialize_ekf(true_state)

        filters[name] = {
            "X": X,
            "P": P
        }

    next_update = (
        time.monotonic() + UPDATE_INTERVAL
    )

    next_tle_refresh = (
        time.monotonic() + TLE_REFRESH_INTERVAL
    )

    update_count = 0

    print("\n========================================")
    print("ORBITGUARD MULTI-SATELLITE TRACKING")
    print("========================================")

    print("Satellites:", len(satellite_names))

    for name in satellite_names:
        print(" -", name)

    print("EKF update interval:", UPDATE_INTERVAL, "seconds")
    print("TLE refresh interval:", TLE_REFRESH_INTERVAL, "seconds")
    print("CSV output:", CSV_FILE.name)
    print("Press CTRL+C to stop tracking.")

    try:

        while True:

            sleep_time = next_update - time.monotonic()

            if sleep_time > 0:
                time.sleep(sleep_time)

            # Automatic TLE refresh for all satellites

            tle_refreshed = False

            if time.monotonic() >= next_tle_refresh:

                satellites, tle_refreshed = refresh_all_tles(
                    satellite_names,
                    satellites
                )

                next_tle_refresh = (
                    time.monotonic() + TLE_REFRESH_INTERVAL
                )

            current_time = datetime.now(timezone.utc)

            dt = (
                current_time - previous_time
            ).total_seconds()

            if dt <= 0:
                raise ValueError("Invalid time interval.")

            records = []

            print("\n========================================")
            print("UPDATE:", update_count + 1)
            print("UTC time:", current_time.isoformat())
            print("Time interval:", round(dt, 3), "seconds")
            print("TLE refreshed:", tle_refreshed)
            print("========================================")

            # Process every satellite independently

            for name in satellite_names:

                try:

                    # A. Obtain SGP4 reference state

                    true_state = get_orbital_state(
                        satellites[name],
                        current_time
                    )

                    # B. Retrieve this satellite's filter

                    X = filters[name]["X"]
                    P = filters[name]["P"]

                    # C. Generate its simulated measurements

                    measurements = generate_sensor_measurements(
                        true_state,
                        rng
                    )

                    # D. EKF prediction

                    X_pred, P_pred = ekf_prediction(
                        X,
                        P,
                        dt
                    )

                    # E. EKF correction

                    measurement_row = pd.Series(
                        measurements
                    )

                    X, P = ekf_measurement_update(
                        X_pred,
                        P_pred,
                        measurement_row
                    )

                    # F. Store updated filter state

                    filters[name]["X"] = X
                    filters[name]["P"] = P

                    # G. Calculate estimation errors

                    state_error = X - true_state

                    position_error = np.linalg.norm(
                        state_error[:3]
                    )

                    velocity_error = np.linalg.norm(
                        state_error[3:]
                    )

                    # H. Calculate uncertainties

                    position_uncertainty = np.sqrt(
                        max(0.0, np.trace(P[:3, :3]))
                    )

                    velocity_uncertainty = np.sqrt(
                        max(0.0, np.trace(P[3:, 3:]))
                    )

                    # I. Prepare this satellite's CSV record

                    record = {

                        "Timestamp_UTC":
                            current_time.isoformat(),

                        "Satellite":
                            name,

                        "Time_Interval_s":
                            dt,

                        "TLE_Refreshed":
                            tle_refreshed,

                        "Estimated_X_km":
                            X[0],

                        "Estimated_Y_km":
                            X[1],

                        "Estimated_Z_km":
                            X[2],

                        "Estimated_VX_km_s":
                            X[3],

                        "Estimated_VY_km_s":
                            X[4],

                        "Estimated_VZ_km_s":
                            X[5],

                        "LiDAR_Range_km":
                            measurements["LiDAR_Range_km"],

                        "Radar_Radial_Velocity_km_s":
                            measurements["Radar_Radial_Velocity_km_s"],

                        "Optical_Azimuth_deg":
                            measurements["Optical_Azimuth_deg"],

                        "Optical_Elevation_deg":
                            measurements["Optical_Elevation_deg"],

                        "Position_Error_km":
                            position_error,

                        "Velocity_Error_km_s":
                            velocity_error,

                        "Position_Uncertainty_km":
                            position_uncertainty,

                        "Velocity_Uncertainty_km_s":
                            velocity_uncertainty
                    }

                    records.append(record)

                    # J. Display this satellite's results

                    print(f"\nSatellite: {name}")

                    print(
                        "Estimated position (km):",
                        np.round(X[:3], 4)
                    )

                    print(
                        "Estimated velocity (km/s):",
                        np.round(X[3:], 6)
                    )

                    print(
                        "Position error (km):",
                        round(position_error, 6)
                    )

                    print(
                        "Velocity error (km/s):",
                        round(velocity_error, 6)
                    )

                    print(
                        "Position uncertainty (km):",
                        round(position_uncertainty, 6)
                    )

                    print(
                        "Velocity uncertainty (km/s):",
                        round(velocity_uncertainty, 6)
                    )

                except Exception as error:

                    print(
                        f"ERROR tracking {name}: {error}"
                    )

            # Save all successfully processed satellites together

            if records:

                try:

                    save_continuous_results(records)

                    print("\nCSV status: Saved")
                    print("Records saved this update:", len(records))

                except Exception as error:

                    print("\nCSV logging error:", error)

            else:

                print("\nNo satellite records were saved.")

            previous_time = current_time

            update_count += 1

            next_update += UPDATE_INTERVAL

            if next_update <= time.monotonic():

                next_update = (
                    time.monotonic() + UPDATE_INTERVAL
                )

    except KeyboardInterrupt:

        print("\n\n========================================")
        print("ORBITGUARD TRACKING STOPPED")
        print("========================================")

        print("Total update cycles:", update_count)
        print("Satellites configured:", len(satellite_names))
        print("CSV file:", CSV_FILE)
        print("Tracking stopped by user.")


# ==========================================
# 15. START PROGRAM
# ==========================================

if __name__ == "__main__":

    run_continuous_tracking()
