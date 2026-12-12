
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ORBITGUARD | ActiveSense",
    page_icon="🛰️",
    layout="wide"
)

PROJECT = Path(__file__).parent

EKF_FILE = PROJECT / "continuous_ekf_results.csv"
ANOMALY_FILE = PROJECT / "anomaly_results.csv"

MU = 398600.4418
EARTH_RADIUS = 6371.0

POSITION_ANOMALY_THRESHOLD_KM = 5.0
VELOCITY_ANOMALY_THRESHOLD_KM_S = 0.02

POSITION_UNCERTAINTY_THRESHOLD_KM = 5.0
VELOCITY_UNCERTAINTY_THRESHOLD_KM_S = 0.02

WARNING_DISTANCE_KM = 10.0

PREDICTION_HORIZON_SECONDS = 1800
PREDICTION_STEP_SECONDS = 10

REFRESH_SECONDS = 5


# ============================================================
# 2. GENERAL FUNCTIONS
# ============================================================

def safe_float(value):

    try:
        value = float(value)

        if np.isfinite(value):
            return value

        return np.nan

    except (ValueError, TypeError):
        return np.nan


def format_value(value, digits=3, unit=""):

    if pd.isna(value):
        return "N/A"

    return f"{value:.{digits}f} {unit}".strip()


def load_csv(file_path):

    if not file_path.exists():
        return None

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            return None

        return df

    except Exception as error:
        st.error(f"Could not read {file_path.name}: {error}")
        return None


def prepare_ekf_data(df):

    if df is None:
        return None

    required = [
        "Timestamp_UTC",
        "Satellite",
        "Estimated_X_km",
        "Estimated_Y_km",
        "Estimated_Z_km",
        "Estimated_VX_km_s",
        "Estimated_VY_km_s",
        "Estimated_VZ_km_s"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        st.error(
            "Missing required columns in continuous_ekf_results.csv: "
            + ", ".join(missing)
        )
        return None

    df = df.copy()

    df["Timestamp_UTC"] = pd.to_datetime(
        df["Timestamp_UTC"],
        utc=True,
        errors="coerce"
    )

    numeric_columns = [
        "Estimated_X_km",
        "Estimated_Y_km",
        "Estimated_Z_km",
        "Estimated_VX_km_s",
        "Estimated_VY_km_s",
        "Estimated_VZ_km_s",
        "Position_Error_km",
        "Velocity_Error_km_s",
        "Position_Uncertainty_km",
        "Velocity_Uncertainty_km_s",
        "LiDAR_Range_km",
        "Radar_Radial_Velocity_km_s",
        "Optical_Azimuth_deg",
        "Optical_Elevation_deg"
    ]

    for column in numeric_columns:

        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    df = df.dropna(
        subset=[
            "Timestamp_UTC",
            "Satellite",
            "Estimated_X_km",
            "Estimated_Y_km",
            "Estimated_Z_km",
            "Estimated_VX_km_s",
            "Estimated_VY_km_s",
            "Estimated_VZ_km_s"
        ]
    )

    return df.sort_values("Timestamp_UTC")


# ============================================================
# 3. LATEST SATELLITE STATES
# ============================================================

def get_latest_states(df):

    latest = (
        df.sort_values("Timestamp_UTC")
        .groupby("Satellite", as_index=False)
        .tail(1)
        .copy()
    )

    latest = latest.sort_values("Satellite")

    states = {}

    for _, row in latest.iterrows():

        name = row["Satellite"]

        position = np.array([
            row["Estimated_X_km"],
            row["Estimated_Y_km"],
            row["Estimated_Z_km"]
        ], dtype=float)

        velocity = np.array([
            row["Estimated_VX_km_s"],
            row["Estimated_VY_km_s"],
            row["Estimated_VZ_km_s"]
        ], dtype=float)

        states[name] = {
            "position": position,
            "velocity": velocity,
            "timestamp": row["Timestamp_UTC"],
            "row": row
        }

    return latest, states


# ============================================================
# 4. ANOMALY DETECTION
# ============================================================

def detect_anomalies(latest):

    results = []

    for _, row in latest.iterrows():

        reasons = []

        position_error = safe_float(
            row.get("Position_Error_km", np.nan)
        )

        velocity_error = safe_float(
            row.get("Velocity_Error_km_s", np.nan)
        )

        position_uncertainty = safe_float(
            row.get("Position_Uncertainty_km", np.nan)
        )

        velocity_uncertainty = safe_float(
            row.get("Velocity_Uncertainty_km_s", np.nan)
        )

        if (
            not pd.isna(position_error)
            and position_error > POSITION_ANOMALY_THRESHOLD_KM
        ):
            reasons.append("High position error")

        if (
            not pd.isna(velocity_error)
            and velocity_error > VELOCITY_ANOMALY_THRESHOLD_KM_S
        ):
            reasons.append("High velocity error")

        if (
            not pd.isna(position_uncertainty)
            and position_uncertainty > POSITION_UNCERTAINTY_THRESHOLD_KM
        ):
            reasons.append("High position uncertainty")

        if (
            not pd.isna(velocity_uncertainty)
            and velocity_uncertainty > VELOCITY_UNCERTAINTY_THRESHOLD_KM_S
        ):
            reasons.append("High velocity uncertainty")

        status = "ANOMALY" if reasons else "NORMAL"

        results.append({
            "Satellite": row["Satellite"],
            "Timestamp": row["Timestamp_UTC"],
            "Position Error (km)": position_error,
            "Velocity Error (km/s)": velocity_error,
            "Position Uncertainty (km)": position_uncertainty,
            "Velocity Uncertainty (km/s)": velocity_uncertainty,
            "Status": status,
            "Anomaly Reason": (
                ", ".join(reasons) if reasons else "None"
            )
        })

    return pd.DataFrame(results)


# ============================================================
# 5. ORBIT PROPAGATION USING RK4
# ============================================================

def acceleration(position):

    radius = np.linalg.norm(position)

    if radius < 1:
        return np.zeros(3)

    return -MU * position / radius**3


def derivative(state):

    position = state[:3]
    velocity = state[3:]

    return np.concatenate([
        velocity,
        acceleration(position)
    ])


def rk4_step(state, dt):

    k1 = derivative(state)

    k2 = derivative(
        state + 0.5 * dt * k1
    )

    k3 = derivative(
        state + 0.5 * dt * k2
    )

    k4 = derivative(
        state + dt * k3
    )

    return state + (
        dt / 6.0
    ) * (
        k1 + 2*k2 + 2*k3 + k4
    )


def propagate_orbit(position, velocity, duration, step):

    state = np.concatenate([
        position,
        velocity
    ])

    trajectory = []

    elapsed = 0

    while elapsed <= duration:

        trajectory.append(state[:3].copy())

        remaining = duration - elapsed

        if remaining <= 0:
            break

        current_step = min(step, remaining)

        state = rk4_step(
            state,
            current_step
        )

        elapsed += current_step

    return np.array(trajectory)


# ============================================================
# 6. CLOSE APPROACH DETECTION
# ============================================================

def calculate_close_approaches(states):

    results = []

    names = list(states.keys())

    if len(names) < 2:
        return pd.DataFrame()

    trajectories = {}

    for name in names:

        position = states[name]["position"]
        velocity = states[name]["velocity"]

        trajectories[name] = propagate_orbit(
            position,
            velocity,
            PREDICTION_HORIZON_SECONDS,
            PREDICTION_STEP_SECONDS
        )

    for name_a, name_b in combinations(names, 2):

        trajectory_a = trajectories[name_a]
        trajectory_b = trajectories[name_b]

        count = min(
            len(trajectory_a),
            len(trajectory_b)
        )

        relative_positions = (
            trajectory_b[:count] -
            trajectory_a[:count]
        )

        distances = np.linalg.norm(
            relative_positions,
            axis=1
        )

        if len(distances) == 0:
            continue

        current_separation = distances[0]

        minimum_index = int(
            np.argmin(distances)
        )

        minimum_separation = distances[minimum_index]

        tca_seconds = (
            minimum_index *
            PREDICTION_STEP_SECONDS
        )

        velocity_a = states[name_a]["velocity"]
        velocity_b = states[name_b]["velocity"]

        relative_velocity = velocity_b - velocity_a

        relative_speed = np.linalg.norm(
            relative_velocity
        )

        relative_position = (
            states[name_b]["position"] -
            states[name_a]["position"]
        )

        radial_rate = (
            np.dot(relative_position, relative_velocity)
            / current_separation
            if current_separation > 0
            else 0
        )

        closing_speed = -radial_rate

        status = (
            "WARNING"
            if minimum_separation < WARNING_DISTANCE_KM
            else "SAFE"
        )

        results.append({

            "Satellite A": name_a,

            "Satellite B": name_b,

            "Current Separation (km)": current_separation,

            "Minimum Separation (km)": minimum_separation,

            "TCA (minutes)": tca_seconds / 60.0,

            "Current Relative Speed (km/s)": relative_speed,

            "Current Closing Speed (km/s)": closing_speed,

            "Status": status

        })

    result_df = pd.DataFrame(results)

    if not result_df.empty:

        result_df = result_df.sort_values(
            "Minimum Separation (km)"
        )

    return result_df


# ============================================================
# 7. ACTIVESENSE PRIORITIZATION
# ============================================================

def calculate_priority(latest, anomalies, close_approaches):

    anomaly_satellites = set(
        anomalies.loc[
            anomalies["Status"] == "ANOMALY",
            "Satellite"
        ]
    )

    close_warning_satellites = set()

    if not close_approaches.empty:

        warning_rows = close_approaches[
            close_approaches["Status"] == "WARNING"
        ]

        for _, row in warning_rows.iterrows():

            close_warning_satellites.add(
                row["Satellite A"]
            )

            close_warning_satellites.add(
                row["Satellite B"]
            )

    results = []

    for _, row in latest.iterrows():

        name = row["Satellite"]

        position_uncertainty = safe_float(
            row.get("Position_Uncertainty_km", np.nan)
        )

        velocity_uncertainty = safe_float(
            row.get("Velocity_Uncertainty_km_s", np.nan)
        )

        position_error = safe_float(
            row.get("Position_Error_km", np.nan)
        )

        velocity_error = safe_float(
            row.get("Velocity_Error_km_s", np.nan)
        )

        score = 0.0

        if not pd.isna(position_uncertainty):

            score += min(
                position_uncertainty / POSITION_UNCERTAINTY_THRESHOLD_KM,
                1.0
            ) * 30

        if not pd.isna(velocity_uncertainty):

            score += min(
                velocity_uncertainty / VELOCITY_UNCERTAINTY_THRESHOLD_KM_S,
                1.0
            ) * 20

        if not pd.isna(position_error):

            score += min(
                position_error / POSITION_ANOMALY_THRESHOLD_KM,
                1.0
            ) * 15

        if not pd.isna(velocity_error):

            score += min(
                velocity_error / VELOCITY_ANOMALY_THRESHOLD_KM_S,
                1.0
            ) * 15

        if name in anomaly_satellites:
            score += 30

        if name in close_warning_satellites:
            score += 30

        if score >= 70:
            priority = "HIGH"

        elif score >= 35:
            priority = "MEDIUM"

        else:
            priority = "LOW"

        results.append({

            "Satellite": name,

            "Priority Score": round(
                min(score, 100), 2
            ),

            "Priority": priority,

            "Anomaly": (
                "YES"
                if name in anomaly_satellites
                else "NO"
            ),

            "Close Approach": (
                "YES"
                if name in close_warning_satellites
                else "NO"
            )

        })

    result_df = pd.DataFrame(results)

    return result_df.sort_values(
        "Priority Score",
        ascending=False
    )


# ============================================================
# 8. 3D SATELLITE VISUALIZATION
# ============================================================

def create_satellite_plot(latest):

    fig = go.Figure()

    for _, row in latest.iterrows():

        fig.add_trace(
            go.Scatter3d(

                x=[row["Estimated_X_km"]],

                y=[row["Estimated_Y_km"]],

                z=[row["Estimated_Z_km"]],

                mode="markers+text",

                name=row["Satellite"],

                text=[row["Satellite"]],

                textposition="top center",

                marker=dict(
                    size=6
                )

            )
        )

    # Earth sphere

    u = np.linspace(0, 2*np.pi, 35)
    v = np.linspace(0, np.pi, 20)

    x = EARTH_RADIUS * np.outer(
        np.cos(u),
        np.sin(v)
    )

    y = EARTH_RADIUS * np.outer(
        np.sin(u),
        np.sin(v)
    )

    z = EARTH_RADIUS * np.outer(
        np.ones(np.size(u)),
        np.cos(v)
    )

    fig.add_trace(
        go.Surface(

            x=x,
            y=y,
            z=z,

            opacity=0.65,

            showscale=False,

            name="Earth"

        )
    )

    fig.update_layout(

        title="3D Satellite Position View",

        scene=dict(

            xaxis_title="X Position (km)",

            yaxis_title="Y Position (km)",

            zaxis_title="Z Position (km)",

            aspectmode="data"

        ),

        height=650,

        margin=dict(
            l=0,
            r=0,
            t=50,
            b=0
        )

    )

    return fig


# ============================================================
# 9. HISTORICAL ERROR PLOT
# ============================================================

def create_error_plot(df):

    fig = go.Figure()

    if "Position_Error_km" in df.columns:

        for satellite in df["Satellite"].unique():

            part = df[
                df["Satellite"] == satellite
            ]

            fig.add_trace(
                go.Scatter(

                    x=part["Timestamp_UTC"],

                    y=part["Position_Error_km"],

                    mode="lines+markers",

                    name=satellite

                )
            )

    fig.update_layout(

        title="Historical Position Error",

        xaxis_title="Timestamp",

        yaxis_title="Position Error (km)",

        height=400

    )

    return fig


def create_uncertainty_plot(df):

    fig = go.Figure()

    if "Position_Uncertainty_km" not in df.columns:
        return fig

    for satellite in df["Satellite"].unique():

        part = df[
            df["Satellite"] == satellite
        ]

        fig.add_trace(
            go.Scatter(

                x=part["Timestamp_UTC"],

                y=part["Position_Uncertainty_km"],

                mode="lines+markers",

                name=satellite

            )
        )

    fig.update_layout(

        title="Historical Position Uncertainty",

        xaxis_title="Timestamp",

        yaxis_title="Position Uncertainty (km)",

        height=400

    )

    return fig


# ============================================================
# 10. MAIN DASHBOARD
# ============================================================

def dashboard():

    st.title("🛰️ ORBITGUARD")

    st.caption(
        "ActiveSense | Satellite Monitoring, "
        "Anomaly Detection and Close-Approach Screening"
    )

    st.divider()

    # Load data

    df = load_csv(EKF_FILE)

    if df is None:

        st.error(
            "continuous_ekf_results.csv was not found "
            "or contains no data."
        )

        st.info(
            "Place continuous_ekf_results.csv "
            "in the same folder as dashboard_v2.py."
        )

        st.stop()

    df = prepare_ekf_data(df)

    if df is None or df.empty:

        st.error(
            "No valid satellite position records found."
        )

        st.stop()

    latest, states = get_latest_states(df)

    anomalies = detect_anomalies(latest)

    close_approaches = calculate_close_approaches(
        states
    )

    priority = calculate_priority(
        latest,
        anomalies,
        close_approaches
    )

    # --------------------------------------------------------
    # TOP STATUS
    # --------------------------------------------------------

    st.subheader("System Overview")

    anomaly_count = int(
        (anomalies["Status"] == "ANOMALY").sum()
    )

    warning_count = 0

    if not close_approaches.empty:

        warning_count = int(
            (close_approaches["Status"] == "WARNING").sum()
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Satellites Tracked",
        len(states)
    )

    c2.metric(
        "Detected Anomalies",
        anomaly_count
    )

    c3.metric(
        "Close-Approach Warnings",
        warning_count
    )

    c4.metric(
        "Satellite Pairs Screened",
        len(close_approaches)
    )

    latest_time = latest["Timestamp_UTC"].max()

    st.caption(
        f"Latest available data timestamp: {latest_time}"
    )

    st.divider()

    # --------------------------------------------------------
    # AUTOMATIC SYSTEM ALERTS
    # --------------------------------------------------------

    st.subheader("Automatic Threat Monitoring")

    if anomaly_count > 0:

        st.error(
            f"{anomaly_count} satellite(s) have detected anomalies."
        )

        for _, row in anomalies[
            anomalies["Status"] == "ANOMALY"
        ].iterrows():

            st.write(
                f"**{row['Satellite']}** — "
                f"{row['Anomaly Reason']}"
            )

    else:

        st.success(
            "No satellite currently exceeds the configured "
            "anomaly thresholds."
        )

    if warning_count > 0:

        st.error(
            f"{warning_count} satellite pair(s) "
            "have predicted separation below "
            f"{WARNING_DISTANCE_KM:.1f} km."
        )

        for _, row in close_approaches[
            close_approaches["Status"] == "WARNING"
        ].iterrows():

            st.write(
                f"**{row['Satellite A']} and "
                f"{row['Satellite B']}** — "
                f"predicted minimum separation: "
                f"{row['Minimum Separation (km)']:.3f} km, "
                f"TCA: {row['TCA (minutes)']:.2f} minutes."
            )

    else:

        st.success(
            "No predicted pair separation below "
            f"{WARNING_DISTANCE_KM:.1f} km within the "
            "30-minute screening horizon."
        )

    st.divider()

    # --------------------------------------------------------
    # SATELLITE TRACKING
    # --------------------------------------------------------

    st.subheader("Satellite Tracking")

    tracking_columns = [
        "Satellite",
        "Timestamp_UTC",
        "Estimated_X_km",
        "Estimated_Y_km",
        "Estimated_Z_km",
        "Estimated_VX_km_s",
        "Estimated_VY_km_s",
        "Estimated_VZ_km_s"
    ]

    tracking_columns = [
        column for column in tracking_columns
        if column in latest.columns
    ]

    st.dataframe(
        latest[tracking_columns],
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # 3D ORBIT VIEW
    # --------------------------------------------------------

    st.subheader("3D Satellite Visualization")

    st.plotly_chart(
        create_satellite_plot(latest),
        use_container_width=True
    )

    st.caption(
        "Satellite positions are taken from the latest available "
        "EKF records. The Earth is shown for spatial reference."
    )

    st.divider()

    # --------------------------------------------------------
    # ANOMALY ANALYSIS
    # --------------------------------------------------------

    st.subheader("Anomaly Detection Analysis")

    st.write(
        "The following table evaluates the latest available "
        "position and velocity errors and uncertainties."
    )

    st.dataframe(
        anomalies,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Thresholds: position error > 5 km, velocity error > "
        "0.02 km/s, position uncertainty > 5 km, "
        "velocity uncertainty > 0.02 km/s."
    )

    st.divider()

    # --------------------------------------------------------
    # CLOSE APPROACH ANALYSIS
    # --------------------------------------------------------

    st.subheader("Close-Approach Prediction")

    st.write(
        "Each satellite pair is propagated independently using "
        "a two-body gravitational model and RK4 numerical "
        "integration. Their predicted positions are compared "
        "over the next 30 minutes."
    )

    if close_approaches.empty:

        st.info(
            "At least two valid satellite states are needed "
            "for close-approach screening."
        )

    else:

        st.dataframe(
            close_approaches,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "WARNING means predicted minimum separation is below "
        f"{WARNING_DISTANCE_KM} km. This is a prototype screening "
        "result, not an operational collision probability."
    )

    st.divider()

    # --------------------------------------------------------
    # ACTIVESENSE SENSOR PRIORITIZATION
    # --------------------------------------------------------

    st.subheader("ActiveSense Observation Prioritization")

    st.write(
        "Satellites are ranked using available estimation "
        "uncertainties, errors, anomaly status and close-approach "
        "warnings. Higher-priority satellites should receive "
        "more attention during observation planning."
    )

    st.dataframe(
        priority,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------------
    # HISTORICAL ANALYSIS
    # --------------------------------------------------------

    st.subheader("Historical Monitoring")

    tab1, tab2 = st.tabs([
        "Position Error",
        "Position Uncertainty"
    ])

    with tab1:

        st.plotly_chart(
            create_error_plot(df),
            use_container_width=True
        )

    with tab2:

        st.plotly_chart(
            create_uncertainty_plot(df),
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------------
    # SENSOR MEASUREMENTS
    # --------------------------------------------------------

    st.subheader("Multi-Sensor Measurements")

    sensor_columns = [
        "Satellite",
        "LiDAR_Range_km",
        "Radar_Radial_Velocity_km_s",
        "Optical_Azimuth_deg",
        "Optical_Elevation_deg"
    ]

    available_sensor_columns = [
        column for column in sensor_columns
        if column in latest.columns
    ]

    if len(available_sensor_columns) > 1:

        st.dataframe(
            latest[available_sensor_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Sensor measurement columns are not available "
            "in the EKF file."
        )

    st.divider()

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    st.caption(
        "ORBITGUARD | ActiveSense Prototype | "
        "Two-body orbital propagation | EKF-based monitoring"
    )

    st.caption(
        "This prototype does not yet include J2 perturbations, "
        "atmospheric drag, maneuver modelling, covariance-based "
        "collision probability or operational collision avoidance."
    )


# ============================================================
# 11. RUN DASHBOARD
# ============================================================

dashboard()