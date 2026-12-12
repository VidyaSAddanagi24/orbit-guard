
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

import time
from datetime import datetime, timezone
from pathlib import Path
from itertools import combinations


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ORBITGUARD | ActiveSense",
    page_icon="🛰️",
    layout="wide"
)

PROJECT = Path(__file__).parent

EKF_FILE = PROJECT / "continuous_ekf_results.csv"
ORBIT_FILE = PROJECT / "orbital_output.csv"
SENSOR_FILE = PROJECT / "sensor_measurements.csv"
ANOMALY_FILE = PROJECT / "anomaly_results.csv"

MU = 398600.4418
EARTH_RADIUS = 6371.0

WARNING_DISTANCE_KM = 10.0
PREDICTION_HORIZON_SECONDS = 1800
PREDICTION_STEP_SECONDS = 10

REFRESH_SECONDS = 0.5
MAX_HISTORY_POINTS = 250


# ============================================================
# 2. PAGE STYLE
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #07111f;
    color: #e5edf7;
}
[data-testid="stMetric"] {
    background: #101f32;
    border: 1px solid #263b55;
    padding: 14px;
    border-radius: 10px;
}
h1, h2, h3 {
    color: #e5edf7;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SESSION STATE
# ============================================================

defaults = {
    "running": True,
    "playback_speed": 1,
    "sim_elapsed": 0.0,
    "last_tick": time.monotonic(),
    "event_log": [],
    "active_warning_pairs": set(),
    "history": {},
    "reset_requested": False,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def add_event(message, category="INFO"):
    now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

    st.session_state.event_log.insert(0, {
        "time": now,
        "category": category,
        "message": message
    })

    st.session_state.event_log = st.session_state.event_log[:100]


# ============================================================
# 4. FILE LOADING AND COLUMN DETECTION
# ============================================================

def read_csv(path):
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception as error:
        st.warning(f"Could not read {path.name}: {error}")
        return pd.DataFrame()


def find_column(df, candidates):
    if df.empty:
        return None

    lookup = {
        str(column).lower().replace(" ", "").replace("-", "_"): column
        for column in df.columns
    }

    for candidate in candidates:
        key = candidate.lower().replace(" ", "").replace("-", "_")
        if key in lookup:
            return lookup[key]

    return None


def numeric_value(row, candidates):
    for candidate in candidates:
        if candidate is not None and candidate in row.index:
            try:
                value = float(row[candidate])
                if np.isfinite(value):
                    return value
            except (TypeError, ValueError):
                pass

    return None


# ============================================================
# 5. ORBITAL PHYSICS: TWO-BODY MODEL
# ============================================================

def acceleration(r):
    distance = np.linalg.norm(r)

    if distance < 1:
        return np.zeros(3)

    return -MU * r / distance**3


def rk4_step(r, v, dt):
    """
    Fourth-order Runge-Kutta integration.

    State:
        r = position vector in km
        v = velocity vector in km/s
        dt = integration step in seconds
    """

    def derivative(position, velocity):
        return velocity, acceleration(position)

    k1r, k1v = derivative(r, v)

    k2r, k2v = derivative(
        r + 0.5 * dt * k1r,
        v + 0.5 * dt * k1v
    )

    k3r, k3v = derivative(
        r + 0.5 * dt * k2r,
        v + 0.5 * dt * k2v
    )

    k4r, k4v = derivative(
        r + dt * k3r,
        v + dt * k3v
    )

    new_r = r + (dt / 6.0) * (
        k1r + 2*k2r + 2*k3r + k4r
    )

    new_v = v + (dt / 6.0) * (
        k1v + 2*k2v + 2*k3v + k4v
    )

    return new_r, new_v


def propagate(r, v, duration, max_step=10.0):
    """
    Propagate a state for a specified duration.
    Uses smaller RK4 steps for numerical stability.
    """

    current_r = np.array(r, dtype=float).copy()
    current_v = np.array(v, dtype=float).copy()

    if duration <= 0:
        return current_r, current_v

    steps = max(1, int(np.ceil(duration / max_step)))
    dt = duration / steps

    for _ in range(steps):
        current_r, current_v = rk4_step(
            current_r, current_v, dt
        )

    return current_r, current_v


def predict_trajectory(r, v):
    positions = [np.array(r, dtype=float).copy()]

    current_r = np.array(r, dtype=float).copy()
    current_v = np.array(v, dtype=float).copy()

    steps = int(
        PREDICTION_HORIZON_SECONDS /
        PREDICTION_STEP_SECONDS
    )

    for _ in range(steps):
        current_r, current_v = rk4_step(
            current_r,
            current_v,
            PREDICTION_STEP_SECONDS
        )

        positions.append(current_r.copy())

    return np.array(positions)


# ============================================================
# 6. FUTURE CLOSE-APPROACH PREDICTION
# ============================================================

def calculate_close_approaches(states):
    results = []
    trajectories = {}

    for satellite, state in states.items():
        trajectories[satellite] = predict_trajectory(*state)

    for name_a, name_b in combinations(trajectories.keys(), 2):
        a = trajectories[name_a]
        b = trajectories[name_b]

        distances = np.linalg.norm(a - b, axis=1)

        index = int(np.argmin(distances))
        minimum_distance = float(distances[index])

        tca_seconds = index * PREDICTION_STEP_SECONDS

        results.append({
            "Satellite A": name_a,
            "Satellite B": name_b,
            "Minimum Separation (km)": minimum_distance,
            "TCA (seconds)": tca_seconds,
            "TCA (minutes)": tca_seconds / 60.0,
            "Status": (
                "WARNING"
                if minimum_distance < WARNING_DISTANCE_KM
                else "NORMAL"
            )
        })

    return results, trajectories


# ============================================================
# 7. STATE EXTRACTION
# ============================================================

def get_state(row, position_columns, velocity_columns):
    try:
        r = np.array(
            [float(row[column]) for column in position_columns],
            dtype=float
        )

        v = np.array(
            [float(row[column]) for column in velocity_columns],
            dtype=float
        )

        if not np.all(np.isfinite(r)):
            return None

        if not np.all(np.isfinite(v)):
            return None

        return r, v

    except (TypeError, ValueError, KeyError):
        return None


# ============================================================
# 8. SENSOR RECORD
# ============================================================

def latest_sensor_record(sensors, satellite):
    if sensors.empty:
        return None

    sensor_sat_col = find_column(
        sensors, ["Satellite", "Satellite_Name", "Name"]
    )

    if not sensor_sat_col:
        return None

    subset = sensors[
        sensors[sensor_sat_col].astype(str) == str(satellite)
    ].copy()

    if subset.empty:
        return None

    sensor_time_col = find_column(
        subset, ["Timestamp_UTC", "Timestamp"]
    )

    if sensor_time_col:
        subset[sensor_time_col] = pd.to_datetime(
            subset[sensor_time_col],
            errors="coerce",
            utc=True
        )
        subset = subset.sort_values(sensor_time_col)

    return subset.iloc[-1]


# ============================================================
# 9. MAIN DASHBOARD
# ============================================================

@st.fragment(run_every=REFRESH_SECONDS)
def dashboard():

    # --------------------------------------------------------
    # Read source data on each dashboard refresh
    # --------------------------------------------------------

    ekf = read_csv(EKF_FILE)
    orbit = read_csv(ORBIT_FILE)
    sensors = read_csv(SENSOR_FILE)
    anomalies = read_csv(ANOMALY_FILE)

    if ekf.empty:
        st.error(
            "continuous_ekf_results.csv is missing or empty. "
            "Run ekf_continuous.py first."
        )
        return

    sat_col = find_column(
        ekf, ["Satellite", "Satellite_Name", "Name"]
    )

    time_col = find_column(
        ekf, ["Timestamp_UTC", "Timestamp", "UTC_Time"]
    )

    position_columns = [
        find_column(ekf, ["Estimated_X_km", "X_Estimated_km", "X_km"]),
        find_column(ekf, ["Estimated_Y_km", "Y_Estimated_km", "Y_km"]),
        find_column(ekf, ["Estimated_Z_km", "Z_Estimated_km", "Z_km"])
    ]

    velocity_columns = [
        find_column(ekf, ["Estimated_VX_km_s", "VX_Estimated_km_s", "VX_km_s"]),
        find_column(ekf, ["Estimated_VY_km_s", "VY_Estimated_km_s", "VY_km_s"]),
        find_column(ekf, ["Estimated_VZ_km_s", "VZ_Estimated_km_s", "VZ_km_s"])
    ]

    pos_unc_col = find_column(
        ekf, ["Position_Uncertainty_km", "Position_Uncertainty"]
    )

    vel_unc_col = find_column(
        ekf, ["Velocity_Uncertainty_km_s", "Velocity_Uncertainty"]
    )

    if not sat_col:
        st.error("Satellite name column not found in EKF CSV.")
        st.write(list(ekf.columns))
        return

    if not all(position_columns + velocity_columns):
        st.error("Could not identify all six EKF state columns.")
        st.write(list(ekf.columns))
        return

    # --------------------------------------------------------
    # Latest EKF record per satellite
    # --------------------------------------------------------

    work = ekf.copy()

    if time_col:
        work[time_col] = pd.to_datetime(
            work[time_col], errors="coerce", utc=True
        )
        work = work.sort_values(time_col)

    latest = work.groupby(sat_col, as_index=False).tail(1)
    latest = latest.set_index(sat_col, drop=False)

    # --------------------------------------------------------
    # Mission controls
    # --------------------------------------------------------

    st.title("🛰️ ORBITGUARD")
    st.markdown(
        "**SPACE DOMAIN AWARENESS · INTELLIGENT ACTIVESENSE MONITORING**"
    )

    st.subheader("Mission control")

    control_a, control_b, control_c, control_d = st.columns(4)

    with control_a:
        if st.button("▶ START / RESUME", use_container_width=True):
            st.session_state.running = True
            st.session_state.last_tick = time.monotonic()
            add_event("Simulation started or resumed", "CONTROL")

    with control_b:
        if st.button("Ⅱ PAUSE", use_container_width=True):
            st.session_state.running = False
            st.session_state.last_tick = time.monotonic()
            add_event("Simulation paused", "CONTROL")

    with control_c:
        if st.button("↻ RESET", use_container_width=True):
            st.session_state.sim_elapsed = 0.0
            st.session_state.history = {}
            st.session_state.active_warning_pairs = set()
            st.session_state.last_tick = time.monotonic()
            add_event("Simulation clock and trails reset", "CONTROL")

    with control_d:
        playback = st.selectbox(
            "Global playback speed",
            [1, 2, 5, 10],
            index=[1, 2, 5, 10].index(
                st.session_state.playback_speed
            ),
            format_func=lambda value: f"{value}×",
            key="global_playback"
        )

        if playback != st.session_state.playback_speed:
            st.session_state.playback_speed = playback
            st.session_state.last_tick = time.monotonic()
            add_event(
                f"Global playback changed to {playback}x",
                "CONTROL"
            )

    # --------------------------------------------------------
    # Simulation clock
    # --------------------------------------------------------

    now = time.monotonic()

    if st.session_state.running:
        real_delta = max(
            0.0, now - st.session_state.last_tick
        )

        st.session_state.sim_elapsed += (
            real_delta * st.session_state.playback_speed
        )

    st.session_state.last_tick = now

    elapsed = st.session_state.sim_elapsed

    st.caption(
        f"Simulation: {'RUNNING' if st.session_state.running else 'PAUSED'}"
        f" | Simulated elapsed time: {elapsed:.1f} seconds"
        f" | Playback: {st.session_state.playback_speed}x"
        f" | Refresh: {REFRESH_SECONDS}s"
    )

    # --------------------------------------------------------
    # Build initial states
    # --------------------------------------------------------

    base_states = {}
    base_epochs = {}

    for satellite, row in latest.iterrows():
        state = get_state(
            row, position_columns, velocity_columns
        )

        if state is None:
            continue

        name = str(satellite)
        base_states[name] = state

        if time_col:
            epoch = pd.to_datetime(
                row[time_col], errors="coerce", utc=True
            )

            if pd.notna(epoch):
                base_epochs[name] = epoch

    if not base_states:
        st.error("No valid satellite states found.")
        return

    # --------------------------------------------------------
    # Align satellite states to a common epoch
    # --------------------------------------------------------

    common_epoch = None
    epoch_warning = None

    if len(base_epochs) == len(base_states):
        common_epoch = max(base_epochs.values())

        epoch_spread = (
            common_epoch - min(base_epochs.values())
        ).total_seconds()

        if epoch_spread > 300:
            epoch_warning = (
                "Latest EKF records differ by more than five minutes. "
                "Collision comparisons may not be reliable."
            )

    aligned_states = {}

    for satellite, (r, v) in base_states.items():
        if common_epoch is not None:
            age = (
                common_epoch - base_epochs[satellite]
            ).total_seconds()

            r, v = propagate(r, v, age)

        aligned_states[satellite] = (r, v)

    if epoch_warning:
        st.warning(epoch_warning)

    # --------------------------------------------------------
    # Individual satellite velocity controls
    # --------------------------------------------------------

    st.markdown("---")
    st.subheader("🎮 Individual satellite movement controls")

    st.caption(
        "Each multiplier changes that satellite's simulated initial "
        "velocity magnitude. 1.000 means the original EKF velocity. "
        "These changes do not modify the source CSV files."
    )

    velocity_factors = {}

    satellite_names = sorted(aligned_states.keys())

    control_columns = st.columns(2)

    for index, satellite in enumerate(satellite_names):
        key = "velocity_factor_" + satellite.replace(" ", "_")

        if key not in st.session_state:
            st.session_state[key] = 1.0

        with control_columns[index % 2]:
            factor = st.slider(
                f"{satellite} velocity multiplier",
                min_value=0.80,
                max_value=1.20,
                value=float(st.session_state[key]),
                step=0.005,
                format="%.3f",
                key=key
            )

        velocity_factors[satellite] = factor

    # --------------------------------------------------------
    # Calculate adjusted current states
    # --------------------------------------------------------

    current_states = {}

    for satellite, (r, v) in aligned_states.items():
        adjusted_v = v * velocity_factors[satellite]

        current_r, current_v = propagate(
            r,
            adjusted_v,
            elapsed
        )

        current_states[satellite] = (
            current_r,
            current_v
        )

    # --------------------------------------------------------
    # Update movement history
    # --------------------------------------------------------

    for satellite, (r, v) in current_states.items():
        if satellite not in st.session_state.history:
            st.session_state.history[satellite] = []

        history = st.session_state.history[satellite]

        if (
            not history
            or np.linalg.norm(history[-1] - r) > 0.001
        ):
            history.append(r.copy())

        if len(history) > MAX_HISTORY_POINTS:
            st.session_state.history[satellite] = (
                history[-MAX_HISTORY_POINTS:]
            )

    # --------------------------------------------------------
    # Future collision prediction
    # --------------------------------------------------------

    approaches, trajectories = calculate_close_approaches(
        current_states
    )

    warnings = [
        item for item in approaches
        if item["Status"] == "WARNING"
    ]

    # Log warning start and clearing events
    new_warning_pairs = {
        (item["Satellite A"], item["Satellite B"])
        for item in warnings
    }

    previous_warning_pairs = (
        st.session_state.active_warning_pairs
    )

    for pair in new_warning_pairs - previous_warning_pairs:
        item = next(
            result for result in warnings
            if (
                result["Satellite A"],
                result["Satellite B"]
            ) == pair
        )

        add_event(
            f"Predicted close approach: {pair[0]} / {pair[1]}. "
            f"Predicted separation: "
            f"{item['Minimum Separation (km)']:.2f} km",
            "WARNING"
        )

    for pair in previous_warning_pairs - new_warning_pairs:
        add_event(
            f"Close-approach warning cleared: {pair[0]} / {pair[1]}",
            "CLEAR"
        )

    st.session_state.active_warning_pairs = new_warning_pairs

    # --------------------------------------------------------
    # Anomaly status
    # --------------------------------------------------------

    anomaly_satellites = set()

    if not anomalies.empty:
        anomaly_sat_col = find_column(
            anomalies, ["Satellite", "Satellite_Name"]
        )

        anomaly_status_col = find_column(
            anomalies, ["Status", "Anomaly_Status", "Classification"]
        )

        if anomaly_sat_col and anomaly_status_col:
            for _, row in anomalies.iterrows():
                status = str(
                    row[anomaly_status_col]
                ).upper()

                if "ANOMALY" in status:
                    anomaly_satellites.add(
                        str(row[anomaly_sat_col])
                    )

    # --------------------------------------------------------
    # ActiveSense priority engine
    # --------------------------------------------------------

    priority_rows = []

    for satellite, row in latest.iterrows():
        satellite = str(satellite)

        pos_unc = numeric_value(
            row, [pos_unc_col] if pos_unc_col else []
        ) or 0.0

        vel_unc = numeric_value(
            row, [vel_unc_col] if vel_unc_col else []
        ) or 0.0

        anomaly = satellite in anomaly_satellites

        close_warning = any(
            satellite in [
                item["Satellite A"],
                item["Satellite B"]
            ]
            for item in warnings
        )

        score = (
            min(pos_unc / 1.0, 1.0) * 30
            + min(vel_unc / 0.01, 1.0) * 20
        )

        if anomaly:
            score += 30

        if close_warning:
            score += 50

        priority = (
            "HIGH" if score >= 50
            else "MEDIUM" if score >= 20
            else "LOW"
        )

        if close_warning:
            recommendation = "Prioritize both satellites; urgent tracking"
            sensor_recommendation = "Radar + optical follow-up"
        elif anomaly:
            recommendation = "Investigate anomaly with additional observation"
            sensor_recommendation = "Radar and optical confirmation"
        elif pos_unc > 0.5:
            recommendation = "Reduce position uncertainty"
            sensor_recommendation = "Additional radar/LiDAR observation"
        else:
            recommendation = "Continue routine monitoring"
            sensor_recommendation = "Routine observation"

        priority_rows.append({
            "Satellite": satellite,
            "Position uncertainty (km)": pos_unc,
            "Velocity uncertainty (km/s)": vel_unc,
            "Anomaly": "YES" if anomaly else "NO",
            "Close approach": "YES" if close_warning else "NO",
            "ActiveSense score": round(score, 2),
            "Priority": priority,
            "Sensor recommendation": sensor_recommendation,
            "Recommended action": recommendation
        })

    priority_df = pd.DataFrame(priority_rows)

    if not priority_df.empty:
        priority_df = priority_df.sort_values(
            "ActiveSense score",
            ascending=False
        )

    # --------------------------------------------------------
    # Main metrics
    # --------------------------------------------------------

    st.markdown("---")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("TRACKED SATELLITES", len(current_states))
    m2.metric("PREDICTED PAIRS", len(approaches))
    m3.metric("CLOSE-APPROACH WARNINGS", len(warnings))
    m4.metric(
        "HIGH PRIORITY",
        int((priority_df["Priority"] == "HIGH").sum())
        if not priority_df.empty else 0
    )

    # --------------------------------------------------------
    # Automatic alert panel
    # --------------------------------------------------------

    st.subheader("⚠️ Automatic threat monitoring")

    if warnings:
        for item in warnings:
            st.error(
                f"**{item['Satellite A']} ↔ {item['Satellite B']}**  \n"
                f"Predicted minimum separation: "
                f"{item['Minimum Separation (km)']:.3f} km  \n"
                f"Time to closest approach: "
                f"{item['TCA (minutes)']:.2f} minutes"
            )
    else:
        st.success(
            f"No predicted pair separation below "
            f"{WARNING_DISTANCE_KM:.1f} km within the "
            f"{PREDICTION_HORIZON_SECONDS / 60:.0f}-minute "
            "prediction horizon."
        )

    # --------------------------------------------------------
    # Main tabs
    # --------------------------------------------------------

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🌍 ORBIT VIEW",
        "📡 MULTI-SENSOR",
        "🧠 ACTIVESENSE",
        "⚠️ COLLISION PREDICTION",
        "📜 EVENT TIMELINE"
    ])

    # ========================================================
    # TAB 1: MOVING 3D SATELLITES
    # ========================================================

    with tab1:
        st.subheader("Live 3D satellite movement")

        fig = go.Figure()

        # Earth sphere
        u = np.linspace(0, 2*np.pi, 50)
        v = np.linspace(0, np.pi, 30)

        x = EARTH_RADIUS * np.outer(
            np.cos(u), np.sin(v)
        )
        y = EARTH_RADIUS * np.outer(
            np.sin(u), np.sin(v)
        )
        z = EARTH_RADIUS * np.outer(
            np.ones_like(u), np.cos(v)
        )

        fig.add_trace(go.Surface(
            x=x, y=y, z=z,
            colorscale="Blues",
            opacity=0.75,
            showscale=False,
            name="Earth"
        ))

        # Historical simulated movement trails
        for satellite, history in st.session_state.history.items():
            if len(history) > 1:
                hist = np.array(history)

                fig.add_trace(go.Scatter3d(
                    x=hist[:, 0],
                    y=hist[:, 1],
                    z=hist[:, 2],
                    mode="lines",
                    name=f"{satellite} trail",
                    line=dict(width=4)
                ))

        # Future adjusted trajectory lines
        for satellite, trajectory in trajectories.items():
            fig.add_trace(go.Scatter3d(
                x=trajectory[:, 0],
                y=trajectory[:, 1],
                z=trajectory[:, 2],
                mode="lines",
                name=f"{satellite} predicted path",
                line=dict(width=3, dash="dash")
            ))

        # Current moving satellite markers
        for satellite, (r, velocity) in current_states.items():
            fig.add_trace(go.Scatter3d(
                x=[r[0]],
                y=[r[1]],
                z=[r[2]],
                mode="markers+text",
                text=[satellite],
                textposition="top center",
                name=satellite,
                marker=dict(size=7)
            ))

        fig.update_layout(
            template="plotly_dark",
            height=700,
            scene=dict(
                xaxis_title="X (km)",
                yaxis_title="Y (km)",
                zaxis_title="Z (km)",
                aspectmode="data"
            ),
            margin=dict(l=0, r=0, t=20, b=0),
            legend=dict(orientation="h")
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="moving_orbit_plot"
        )

        st.caption(
            "Solid trails show recorded dashboard movement. "
            "Dashed lines show future trajectories calculated "
            "using the adjusted simulated velocities."
        )

        state_rows = []

        for satellite, (r, velocity) in current_states.items():
            state_rows.append({
                "Satellite": satellite,
                "X (km)": round(r[0], 3),
                "Y (km)": round(r[1], 3),
                "Z (km)": round(r[2], 3),
                "Speed (km/s)": round(
                    np.linalg.norm(velocity), 5
                ),
                "Velocity multiplier": velocity_factors[satellite]
            })

        st.dataframe(
            pd.DataFrame(state_rows),
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # TAB 2: MULTI-SENSOR MONITORING
    # ========================================================

    with tab2:
        st.subheader("Radar · LiDAR · Optical monitoring")

        selected_satellite = st.selectbox(
            "Select satellite",
            satellite_names,
            key="sensor_satellite"
        )

        sensor_row = latest_sensor_record(
            sensors, selected_satellite
        )

        if sensor_row is None:
            st.warning("No sensor record found for this satellite.")
        else:
            sensor_fields = [
                ("LiDAR range", [
                    "LiDAR_Range_km",
                    "Lidar_Range_km",
                    "Lidar_Range"
                ], "km"),
                ("Radar range", [
                    "Radar_Range_km",
                    "Radar_Range"
                ], "km"),
                ("Radar radial velocity", [
                    "Radar_Radial_Velocity_km_s",
                    "Radar_Radial_Velocity"
                ], "km/s"),
                ("Optical azimuth", [
                    "Optical_Azimuth_deg",
                    "Azimuth_deg"
                ], "degrees"),
                ("Optical elevation", [
                    "Optical_Elevation_deg",
                    "Elevation_deg"
                ], "degrees")
            ]

            cols = st.columns(3)

            for index, (label, candidates, unit) in enumerate(
                sensor_fields
            ):
                value = numeric_value(sensor_row, candidates)

                with cols[index % 3]:
                    st.metric(
                        label,
                        f"{value:.5f} {unit}"
                        if value is not None else "N/A"
                    )

        r, velocity = current_states[selected_satellite]

        st.markdown("### Simulated current state")

        a, b, c = st.columns(3)
        a.metric("X position", f"{r[0]:.3f} km")
        b.metric("Y position", f"{r[1]:.3f} km")
        c.metric("Z position", f"{r[2]:.3f} km")

        a, b, c = st.columns(3)
        a.metric("VX", f"{velocity[0]:.5f} km/s")
        b.metric("VY", f"{velocity[1]:.5f} km/s")
        c.metric("VZ", f"{velocity[2]:.5f} km/s")

        st.metric(
            "Total simulated speed",
            f"{np.linalg.norm(velocity):.5f} km/s"
        )

        st.caption(
            "Sensor measurements are the latest source CSV readings. "
            "They are not recalculated when you change a simulation slider."
        )

    # ========================================================
    # TAB 3: ACTIVESENSE
    # ========================================================

    with tab3:
        st.subheader("ActiveSense decision engine")

        st.write(
            "ActiveSense uses tracking uncertainty, anomaly status "
            "and predicted close approaches to prioritize observations."
        )

        st.dataframe(
            priority_df,
            use_container_width=True,
            hide_index=True
        )

        if not priority_df.empty:
            top = priority_df.iloc[0]

            st.info(
                f"**Highest-priority satellite: {top['Satellite']}**  \n"
                f"Priority: {top['Priority']}  \n"
                f"Sensor recommendation: {top['Sensor recommendation']}  \n"
                f"Action: {top['Recommended action']}"
            )

        st.markdown("### ActiveSense scoring formula")

        st.latex(
            r"S = 30\\min\\left(\\frac{\\sigma_r}{1.0},1\\right)"
            r"+20\\min\\left(\\frac{\\sigma_v}{0.01},1\\right)"
            r"+30A+50C"
        )

        st.write(
            "A = 1 when an anomaly is detected, otherwise 0. "
            "C = 1 when the satellite is part of a predicted "
            "close-approach warning, otherwise 0."
        )

    # ========================================================
    # TAB 4: COLLISION PREDICTION
    # ========================================================

    with tab4:
        st.subheader("Automatic future close-approach prediction")

        st.caption(
            f"Horizon: {PREDICTION_HORIZON_SECONDS / 60:.0f} minutes | "
            f"Integration step: {PREDICTION_STEP_SECONDS} seconds | "
            f"Warning threshold: {WARNING_DISTANCE_KM:.1f} km"
        )

        if approaches:
            approach_df = pd.DataFrame(approaches).sort_values(
                "Minimum Separation (km)"
            )

            st.dataframe(
                approach_df,
                use_container_width=True,
                hide_index=True
            )

            pair_names = [
                f"{item['Satellite A']} / {item['Satellite B']}"
                for item in approaches
            ]

            selected_pair = st.selectbox(
                "Inspect satellite pair",
                pair_names,
                key="collision_pair"
            )

            pair = next(
                item for item in approaches
                if (
                    f"{item['Satellite A']} / "
                    f"{item['Satellite B']}"
                ) == selected_pair
            )

            a, b, c = st.columns(3)

            a.metric(
                "Predicted minimum separation",
                f"{pair['Minimum Separation (km)']:.3f} km"
            )

            b.metric(
                "Time to closest approach",
                f"{pair['TCA (minutes)']:.2f} min"
            )

            c.metric("Prediction status", pair["Status"])

            name_a = pair["Satellite A"]
            name_b = pair["Satellite B"]

            relative_distances = np.linalg.norm(
                trajectories[name_a] - trajectories[name_b],
                axis=1
            )

            time_axis = (
                np.arange(len(relative_distances))
                * PREDICTION_STEP_SECONDS / 60.0
            )

            distance_fig = go.Figure()

            distance_fig.add_trace(go.Scatter(
                x=time_axis,
                y=relative_distances,
                mode="lines",
                name="Predicted separation"
            ))

            distance_fig.add_hline(
                y=WARNING_DISTANCE_KM,
                line_dash="dash",
                annotation_text="Warning threshold"
            )

            distance_fig.update_layout(
                title="Predicted separation over time",
                xaxis_title="Minutes from current simulation time",
                yaxis_title="Separation (km)",
                template="plotly_dark",
                height=400
            )

            st.plotly_chart(
                distance_fig,
                use_container_width=True
            )

        else:
            st.info("At least two valid satellite states are required.")

        st.warning(
            "This is a two-body simulation-based screening model. "
            "It does not calculate collision probability, include "
            "full orbital perturbations or use covariance-based "
            "encounter uncertainty. A warning is not proof of collision."
        )

    # ========================================================
    # TAB 5: EVENT TIMELINE
    # ========================================================

    with tab5:
        st.subheader("Mission event timeline")

        if st.session_state.event_log:
            for event in st.session_state.event_log:
                category = event["category"]

                message = (
                    f"**{event['time']}** · {category}  \n"
                    f"{event['message']}"
                )

                if category == "WARNING":
                    st.error(message)
                elif category == "CLEAR":
                    st.success(message)
                elif category == "CONTROL":
                    st.info(message)
                else:
                    st.write(message)
        else:
            st.info("No mission events recorded yet.")

    # --------------------------------------------------------
    # Footer
    # --------------------------------------------------------

    st.markdown("---")

    st.caption(
        "ORBITGUARD | Software-based Space Domain Awareness prototype | "
        "Simulated velocity adjustments | Simulated sensor data | "
        "Not an operational collision-avoidance system"
    )


# ============================================================
# 10. RUN DASHBOARD
# ============================================================

dashboard()
