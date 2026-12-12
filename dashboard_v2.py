
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time

from pathlib import Path
from datetime import datetime, timezone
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
ANOMALY_FILE = PROJECT / "anomaly_results.csv"
SENSOR_FILE = PROJECT / "sensor_measurements.csv"

MU = 398600.4418
EARTH_RADIUS = 6371.0

WARNING_DISTANCE_KM = 10.0

PREDICTION_HORIZON_SECONDS = 1800
PREDICTION_STEP_SECONDS = 10

REFRESH_SECONDS = 0.5
MAX_HISTORY_POINTS = 250

POSITION_ERROR_LIMIT = 5.0
VELOCITY_ERROR_LIMIT = 0.02
POSITION_UNCERTAINTY_LIMIT = 5.0
VELOCITY_UNCERTAINTY_LIMIT = 0.02

DEMO_INITIAL_SEPARATION_KM = 30.0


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

    "demo_anomaly_active": False,
    "demo_anomaly_satellite": None,

    "demo_close_active": False,
    "demo_close_pair": None,
    "demo_close_reference": None,
    "demo_close_direction": None,
    "demo_close_start_separation": DEMO_INITIAL_SEPARATION_KM,
    "demo_closing_speed": 0.10,

    # ActiveSense observation scheduler
    "observation_schedule": {}
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def add_event(message, category="INFO"):

    now = datetime.now(timezone.utc).strftime(
        "%H:%M:%S UTC"
    )

    st.session_state.event_log.insert(0, {
        "time": now,
        "category": category,
        "message": message
    })

    st.session_state.event_log = (
        st.session_state.event_log[:100]
    )

def update_observation_schedule(priority_df):

    if "observation_schedule" not in st.session_state:
        st.session_state.observation_schedule = {}

    current_time = time.time()
    schedule_store = st.session_state.observation_schedule

    schedule_rows = []

    for _, row in priority_df.iterrows():

        satellite = str(row["Satellite"])
        score = float(row["ActiveSense score"])

        is_close = str(row["Close approach"]) == "YES"

        has_anomaly = (
            str(row["Real anomaly"]) == "YES"
            or str(row["Simulated anomaly"]) == "YES"
        )

        # Determine next observation interval
        if is_close:
            interval = 2
        elif has_anomaly:
            interval = 5
        elif score >= 50:
            interval = 10
        elif score >= 20:
            interval = 15
        else:
            interval = 30

        existing = schedule_store.get(satellite)

        # Create or update schedule when required
        if (
            existing is None
            or existing["interval"] != interval
        ):
            next_due = current_time + interval * 60

            schedule_store[satellite] = {
                "interval": interval,
                "next_due": next_due
            }

        else:
            next_due = existing["next_due"]

        status = "SCHEDULED"

        # Check whether observation is due
        if current_time >= next_due:

            add_event(
                f"OBSERVATION DUE: {satellite}. "
                f"Recommended sensor: {row['Sensor recommendation']}. "
                f"Action: {row['Recommended action']}",
                "OBSERVATION"
            )

            next_due = current_time + interval * 60

            schedule_store[satellite]["next_due"] = next_due

            status = "OBSERVATION DUE"

        remaining = max(0, int(next_due - current_time))

        minutes, seconds = divmod(remaining, 60)

        next_time = datetime.fromtimestamp(
            next_due,
            timezone.utc
        ).strftime("%H:%M:%S UTC")

        schedule_rows.append({

            "Observation interval": f"{interval} min",

            "Next observation (UTC)": next_time,

            "Countdown": f"{minutes:02d}:{seconds:02d}",

            "Schedule status": status

        })

    schedule_df = pd.DataFrame(
        schedule_rows,
        index=priority_df.index
    )

    priority_df = pd.concat(
        [priority_df, schedule_df],
        axis=1
    )

    st.session_state.observation_schedule = schedule_store

    return priority_df



# ============================================================
# 4. FILE AND DATA HELPERS
# ============================================================

def read_csv(path):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception as error:
        st.warning(
            f"Could not read {path.name}: {error}"
        )
        return pd.DataFrame()


def normalize_name(value):

    return (
        str(value)
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
    )


def find_column(df, candidates):

    if df.empty:
        return None

    lookup = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:

        key = normalize_name(candidate)

        if key in lookup:
            return lookup[key]

    return None


def numeric_value(row, candidates):

    for candidate in candidates:

        if candidate is None:
            continue

        if candidate not in row.index:
            continue

        try:

            value = float(row[candidate])

            if np.isfinite(value):
                return value

        except (TypeError, ValueError):
            pass

    return None


def get_state(row, position_columns, velocity_columns):

    try:

        r = np.array(
            [float(row[c]) for c in position_columns],
            dtype=float
        )

        v = np.array(
            [float(row[c]) for c in velocity_columns],
            dtype=float
        )

        if not np.all(np.isfinite(r)):
            return None

        if not np.all(np.isfinite(v)):
            return None

        return r, v

    except (TypeError, ValueError, KeyError):
        return None


def get_latest_rows(df, satellite_column, time_column):

    work = df.copy()

    if time_column:

        work[time_column] = pd.to_datetime(
            work[time_column],
            errors="coerce",
            utc=True
        )

        work = work.sort_values(time_column)

    return (
        work.groupby(satellite_column, as_index=False)
        .tail(1)
        .set_index(satellite_column, drop=False)
    )


# ============================================================
# 5. ORBITAL PHYSICS: TWO-BODY RK4
# ============================================================

def acceleration(r):

    distance = np.linalg.norm(r)

    if distance < 1:
        return np.zeros(3)

    return -MU * r / distance**3


def rk4_step(r, v, dt):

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


def propagate(r, v, duration, max_step=5.0):

    current_r = np.array(r, dtype=float).copy()
    current_v = np.array(v, dtype=float).copy()

    if duration <= 0:
        return current_r, current_v

    steps = max(
        1,
        int(np.ceil(duration / max_step))
    )

    dt = duration / steps

    for _ in range(steps):

        current_r, current_v = rk4_step(
            current_r,
            current_v,
            dt
        )

    return current_r, current_v


def predict_trajectory(r, v):

    positions = [
        np.array(r, dtype=float).copy()
    ]

    velocities = [
        np.array(v, dtype=float).copy()
    ]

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
        velocities.append(current_v.copy())

    return np.array(positions), np.array(velocities)


# ============================================================
# 6. AUTOMATIC CLOSE-APPROACH PREDICTION
# ============================================================

def calculate_close_approaches(states):

    results = []
    trajectories = {}
    velocity_trajectories = {}

    for satellite, state in states.items():

        positions, velocities = predict_trajectory(
            *state
        )

        trajectories[satellite] = positions
        velocity_trajectories[satellite] = velocities

    for name_a, name_b in combinations(
        trajectories.keys(), 2
    ):

        trajectory_a = trajectories[name_a]
        trajectory_b = trajectories[name_b]

        velocity_a = velocity_trajectories[name_a]
        velocity_b = velocity_trajectories[name_b]

        relative_positions = trajectory_b - trajectory_a
        relative_velocities = velocity_b - velocity_a

        distances = np.linalg.norm(
            relative_positions,
            axis=1
        )

        index = int(np.argmin(distances))

        current_separation = float(distances[0])

        minimum_separation = float(
            distances[index]
        )

        tca_seconds = (
            index * PREDICTION_STEP_SECONDS
        )

        current_relative_speed = float(
            np.linalg.norm(relative_velocities[0])
        )

        if current_separation > 0:

            radial_rate = float(
                np.dot(
                    relative_positions[0],
                    relative_velocities[0]
                ) / current_separation
            )

        else:
            radial_rate = 0.0

        current_closing_speed = -radial_rate

        relative_speed_at_tca = float(
            np.linalg.norm(relative_velocities[index])
        )

        results.append({

            "Satellite A": name_a,

            "Satellite B": name_b,

            "Current Separation (km)": current_separation,

            "Minimum Separation (km)": minimum_separation,

            "TCA (seconds)": tca_seconds,

            "TCA (minutes)": tca_seconds / 60.0,

            "Current Relative Speed (km/s)": current_relative_speed,

            "Current Closing Speed (km/s)": current_closing_speed,

            "Relative Speed at TCA (km/s)": relative_speed_at_tca,

            "Status": (
                "WARNING"
                if minimum_separation < WARNING_DISTANCE_KM
                else "NORMAL"
            )

        })

    return results, trajectories, velocity_trajectories


# ============================================================
# 7. ANOMALY DETECTION
# ============================================================

def detect_anomalies(latest, anomalies):

    anomaly_info = {}

    if not anomalies.empty:

        anomaly_sat_col = find_column(
            anomalies,
            ["Satellite", "Satellite_Name", "Name"]
        )

        status_col = find_column(
            anomalies,
            ["Status", "Anomaly_Status", "Classification"]
        )

        reason_col = find_column(
            anomalies,
            ["Anomaly_Reason", "Reason", "Description"]
        )

        time_col = find_column(
            anomalies,
            ["Timestamp_UTC", "Timestamp"]
        )

        if anomaly_sat_col and status_col:

            anomaly_latest = get_latest_rows(
                anomalies,
                anomaly_sat_col,
                time_col
            )

            for satellite, row in anomaly_latest.iterrows():

                status = str(
                    row[status_col]
                ).strip().upper()

                is_anomaly = (
                    status in [
                        "ANOMALY",
                        "ABNORMAL",
                        "WARNING",
                        "ALERT",
                        "CRITICAL"
                    ]
                    or (
                        "ANOMALY" in status
                        and "NO ANOMALY" not in status
                    )
                )

                if is_anomaly:

                    reason = (
                        str(row[reason_col])
                        if reason_col is not None
                        else "Flagged in anomaly CSV"
                    )

                    anomaly_info[str(satellite)] = reason

    position_error_col = find_column(
        latest,
        ["Position_Error_km", "Position_Error"]
    )

    velocity_error_col = find_column(
        latest,
        ["Velocity_Error_km_s", "Velocity_Error"]
    )

    position_unc_col = find_column(
        latest,
        ["Position_Uncertainty_km", "Position_Uncertainty"]
    )

    velocity_unc_col = find_column(
        latest,
        ["Velocity_Uncertainty_km_s", "Velocity_Uncertainty"]
    )

    for satellite, row in latest.iterrows():

        satellite = str(satellite)
        reasons = []

        position_error = numeric_value(
            row,
            [position_error_col] if position_error_col else []
        )

        velocity_error = numeric_value(
            row,
            [velocity_error_col] if velocity_error_col else []
        )

        position_uncertainty = numeric_value(
            row,
            [position_unc_col] if position_unc_col else []
        )

        velocity_uncertainty = numeric_value(
            row,
            [velocity_unc_col] if velocity_unc_col else []
        )

        if (
            position_error is not None
            and abs(position_error) > POSITION_ERROR_LIMIT
        ):
            reasons.append(
                f"Position error: {position_error:.3f} km"
            )

        if (
            velocity_error is not None
            and abs(velocity_error) > VELOCITY_ERROR_LIMIT
        ):
            reasons.append(
                f"Velocity error: {velocity_error:.5f} km/s"
            )

        if (
            position_uncertainty is not None
            and position_uncertainty > POSITION_UNCERTAINTY_LIMIT
        ):
            reasons.append(
                f"Position uncertainty: {position_uncertainty:.3f} km"
            )

        if (
            velocity_uncertainty is not None
            and velocity_uncertainty > VELOCITY_UNCERTAINTY_LIMIT
        ):
            reasons.append(
                f"Velocity uncertainty: {velocity_uncertainty:.5f} km/s"
            )

        if reasons:

            anomaly_info[satellite] = "; ".join(reasons)

    return anomaly_info


# ============================================================
# 8. SENSOR RECORD
# ============================================================

def get_sensor_record(sensors, latest, satellite):

    if not sensors.empty:

        sat_col = find_column(
            sensors,
            ["Satellite", "Satellite_Name", "Name"]
        )

        time_col = find_column(
            sensors,
            ["Timestamp_UTC", "Timestamp"]
        )

        if sat_col:

            subset = sensors[
                sensors[sat_col].astype(str) == str(satellite)
            ].copy()

            if not subset.empty:

                if time_col:

                    subset[time_col] = pd.to_datetime(
                        subset[time_col],
                        errors="coerce",
                        utc=True
                    )

                    subset = subset.sort_values(time_col)

                return subset.iloc[-1]

    if satellite in latest.index:
        return latest.loc[satellite]

    return None


# ============================================================
# 9. ACTIVESENSE OBSERVATION SCHEDULER
# ============================================================

def get_observation_interval(row):

    if row["Close approach"] == "YES":
        return 2

    if (
        row["Real anomaly"] == "YES"
        or row["Simulated anomaly"] == "YES"
    ):
        return 5

    if row["Priority"] == "HIGH":
        return 10

    if row["Priority"] == "MEDIUM":
        return 15

    return 30


def update_observation_schedule(priority_df):

    if priority_df.empty:
        return priority_df

    now = time.time()

    schedules = st.session_state.observation_schedule

    intervals = []
    next_observations = []
    countdowns = []
    schedule_statuses = []

    for _, row in priority_df.iterrows():

        satellite = str(row["Satellite"])

        interval_minutes = get_observation_interval(row)

        interval_seconds = interval_minutes * 60

        existing = schedules.get(satellite)

        # Create a new schedule if necessary.
        # If priority changes, use the new interval.
        if (
            existing is None
            or existing["interval_minutes"] != interval_minutes
        ):

            next_due = now + interval_seconds

            schedules[satellite] = {
                "interval_minutes": interval_minutes,
                "next_due": next_due,
                "last_due_event": None
            }

            status = "SCHEDULED"

        else:

            next_due = existing["next_due"]
            status = "SCHEDULED"

        # Check whether the next observation is due.
        if now >= next_due:

            status = "OBSERVATION DUE"

            add_event(
                f"OBSERVATION DUE: {satellite}. "
                f"Recommended sensor: {row['Sensor recommendation']}. "
                f"Recommended action: {row['Recommended action']}",
                "OBSERVATION"
            )

            # Schedule the following observation.
            next_due = now + interval_seconds

            schedules[satellite]["next_due"] = next_due
            schedules[satellite]["last_due_event"] = now

        remaining = max(
            0,
            int(next_due - now)
        )

        minutes, seconds = divmod(remaining, 60)

        countdown = f"{minutes:02d}:{seconds:02d}"

        next_time = datetime.fromtimestamp(
            next_due,
            timezone.utc
        ).strftime("%H:%M:%S UTC")

        intervals.append(
            f"{interval_minutes} min"
        )

        next_observations.append(next_time)

        countdowns.append(countdown)

        schedule_statuses.append(status)

    priority_df = priority_df.copy()

    priority_df["Observation interval"] = intervals

    priority_df["Next observation (UTC)"] = next_observations

    priority_df["Countdown"] = countdowns

    priority_df["Schedule status"] = schedule_statuses

    st.session_state.observation_schedule = schedules

    return priority_df


# ============================================================
# 10. MAIN DASHBOARD
# ============================================================

@st.fragment(run_every=REFRESH_SECONDS)
def dashboard():

    ekf = read_csv(EKF_FILE)
    anomalies = read_csv(ANOMALY_FILE)
    sensors = read_csv(SENSOR_FILE)

    # --------------------------------------------------------
    # CHECK INPUT FILE
    # --------------------------------------------------------

    if ekf.empty:

        st.error(
            "continuous_ekf_results.csv is missing or empty. "
            "Run your continuous EKF program first."
        )

        return

    sat_col = find_column(
        ekf,
        ["Satellite", "Satellite_Name", "Name"]
    )

    time_col = find_column(
        ekf,
        ["Timestamp_UTC", "Timestamp", "UTC_Time"]
    )

    position_columns = [
        find_column(
            ekf,
            ["Estimated_X_km", "X_Estimated_km", "X_km"]
        ),
        find_column(
            ekf,
            ["Estimated_Y_km", "Y_Estimated_km", "Y_km"]
        ),
        find_column(
            ekf,
            ["Estimated_Z_km", "Z_Estimated_km", "Z_km"]
        )
    ]

    velocity_columns = [
        find_column(
            ekf,
            ["Estimated_VX_km_s", "VX_Estimated_km_s", "VX_km_s"]
        ),
        find_column(
            ekf,
            ["Estimated_VY_km_s", "VY_Estimated_km_s", "VY_km_s"]
        ),
        find_column(
            ekf,
            ["Estimated_VZ_km_s", "VZ_Estimated_km_s", "VZ_km_s"]
        )
    ]

    if not sat_col:

        st.error("Satellite column not found in EKF CSV.")
        st.write(list(ekf.columns))
        return

    if not all(position_columns + velocity_columns):

        st.error("Could not identify all six EKF state columns.")
        st.write(list(ekf.columns))
        return

    # --------------------------------------------------------
    # LATEST EKF RECORDS
    # --------------------------------------------------------

    work = ekf.copy()

    if time_col:

        work[time_col] = pd.to_datetime(
            work[time_col],
            errors="coerce",
            utc=True
        )

        work = work.sort_values(time_col)

    latest = (
        work.groupby(sat_col, as_index=False)
        .tail(1)
        .set_index(sat_col, drop=False)
    )

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    st.title("🛰️ ORBITGUARD")

    st.markdown(
        "**SPACE DOMAIN AWARENESS · INTELLIGENT ACTIVESENSE MONITORING**"
    )

    # --------------------------------------------------------
    # MISSION CONTROL
    # --------------------------------------------------------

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

            st.session_state.demo_anomaly_active = False
            st.session_state.demo_anomaly_satellite = None

            st.session_state.demo_close_active = False
            st.session_state.demo_close_pair = None
            st.session_state.demo_close_reference = None
            st.session_state.demo_close_direction = None
            st.session_state.demo_close_start_separation = (
                DEMO_INITIAL_SEPARATION_KM
            )
            st.session_state.demo_closing_speed = 0.10

            # Reset observation schedules
            st.session_state.observation_schedule = {}

            st.session_state.last_tick = time.monotonic()

            for satellite in latest[sat_col].astype(str):

                key = "velocity_factor_" + satellite.replace(" ", "_")
                st.session_state[key] = 1.0

            add_event(
                "All demonstrations, speed modifications and "
                "observation schedules reset",
                "CLEAR"
            )

            st.rerun()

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
                f"Playback speed changed to {playback}x",
                "CONTROL"
            )

    # --------------------------------------------------------
    # SIMULATION CLOCK
    # --------------------------------------------------------

    now = time.monotonic()

    if st.session_state.running:

        real_delta = max(
            0.0,
            now - st.session_state.last_tick
        )

        st.session_state.sim_elapsed += (
            real_delta * st.session_state.playback_speed
        )

    st.session_state.last_tick = now

    elapsed = st.session_state.sim_elapsed

    st.caption(
        f"Simulation: "
        f"{'RUNNING' if st.session_state.running else 'PAUSED'}"
        f" | Elapsed: {elapsed:.1f} seconds"
        f" | Playback: {st.session_state.playback_speed}x"
    )

    # --------------------------------------------------------
    # BUILD BASE SATELLITE STATES
    # --------------------------------------------------------

    base_states = {}
    base_epochs = {}

    for satellite, row in latest.iterrows():

        state = get_state(
            row,
            position_columns,
            velocity_columns
        )

        if state is None:
            continue

        name = str(satellite)
        base_states[name] = state

        if time_col:

            epoch = pd.to_datetime(
                row[time_col],
                errors="coerce",
                utc=True
            )

            if pd.notna(epoch):
                base_epochs[name] = epoch

    if not base_states:

        st.error("No valid satellite states found.")
        return

    # --------------------------------------------------------
    # ALIGN EPOCHS
    # --------------------------------------------------------

    common_epoch = None

    if len(base_epochs) == len(base_states):

        common_epoch = max(base_epochs.values())

        spread = (
            common_epoch - min(base_epochs.values())
        ).total_seconds()

        if spread > 300:

            st.warning(
                "Latest satellite records differ by more than "
                "five minutes. Pair comparisons may be unreliable."
            )

    aligned_states = {}

    for satellite, (r, v) in base_states.items():

        if common_epoch is not None:

            age = (
                common_epoch - base_epochs[satellite]
            ).total_seconds()

            r, v = propagate(r, v, age)

        aligned_states[satellite] = (r, v)

    satellite_names = sorted(aligned_states.keys())

    # --------------------------------------------------------
    # INDIVIDUAL VELOCITY CONTROLS
    # --------------------------------------------------------

    st.markdown("---")
    st.subheader("🎮 Individual satellite speed controls")

    st.caption(
        "1.000 means original EKF velocity. "
        "Changing this multiplier modifies the simulated velocity "
        "and trajectory, not your original CSV."
    )

    velocity_factors = {}

    control_columns = st.columns(2)

    for index, satellite in enumerate(satellite_names):

        key = "velocity_factor_" + satellite.replace(" ", "_")

        if key not in st.session_state:
            st.session_state[key] = 1.0

        with control_columns[index % 2]:

            velocity_factors[satellite] = st.slider(
                f"{satellite} velocity multiplier",
                min_value=0.80,
                max_value=1.20,
                value=float(st.session_state[key]),
                step=0.005,
                format="%.3f",
                key=key
            )

    # --------------------------------------------------------
    # DEMONSTRATION CONTROLS
    # --------------------------------------------------------

    st.markdown("---")
    st.header("Controlled demonstration scenarios")

    st.caption(
        "Demonstrations use simulated states only. "
        "They do not modify the original EKF or anomaly CSV files."
    )

    demo_col1, demo_col2 = st.columns(2)

    # --------------------------------------------------------
    # ANOMALY DEMONSTRATION
    # --------------------------------------------------------

    with demo_col1:

        st.subheader("⚠️ Anomaly demonstration")

        chosen_anomaly_sat = st.selectbox(
            "Select satellite",
            satellite_names,
            key="demo_anomaly_selection"
        )

        if st.button(
            "Trigger Simulated Anomaly",
            key="trigger_demo_anomaly",
            use_container_width=True
        ):

            st.session_state.demo_anomaly_active = True

            st.session_state.demo_anomaly_satellite = (
                chosen_anomaly_sat
            )

            add_event(
                f"SIMULATED ANOMALY activated for {chosen_anomaly_sat}",
                "WARNING"
            )

        if st.button(
            "Reset Anomaly Demo",
            key="reset_demo_anomaly",
            use_container_width=True
        ):

            st.session_state.demo_anomaly_active = False
            st.session_state.demo_anomaly_satellite = None

            add_event(
                "Simulated anomaly demonstration cleared",
                "CLEAR"
            )

        if st.session_state.demo_anomaly_active:

            st.error(
                "SIMULATED ANOMALY ACTIVE: "
                + str(st.session_state.demo_anomaly_satellite)
            )

    # --------------------------------------------------------
    # SYNTHETIC CLOSE-APPROACH DEMONSTRATION
    # --------------------------------------------------------

    with demo_col2:

        st.subheader("🚀 Controlled close-approach demonstration")

        chosen_reference = st.selectbox(
            "Select reference satellite",
            satellite_names,
            key="demo_close_selection"
        )

        closing_speed = st.slider(
            "Synthetic companion closing speed (km/s)",
            min_value=0.02,
            max_value=0.20,
            value=0.10,
            step=0.01,
            key="demo_closing_speed_slider"
        )

        st.caption(
            "The synthetic companion begins 30 km from the selected "
            "satellite. It is separate from your real EKF records."
        )

        if not st.session_state.demo_close_active:

            if st.button(
                "▶ START CLOSE-APPROACH DEMO",
                key="trigger_demo_close",
                use_container_width=True
            ):

                reference_r, reference_v = aligned_states[
                    chosen_reference
                ]

                speed_norm = np.linalg.norm(reference_v)

                if speed_norm > 0:

                    direction = reference_v / speed_norm

                    demo_name = (
                        "SIM-DEMO-" + chosen_reference
                    )

                    st.session_state.demo_close_active = True

                    st.session_state.demo_close_reference = (
                        chosen_reference
                    )

                    st.session_state.demo_close_direction = (
                        direction.tolist()
                    )

                    st.session_state.demo_close_start_separation = (
                        DEMO_INITIAL_SEPARATION_KM
                    )

                    st.session_state.demo_closing_speed = (
                        closing_speed
                    )

                    st.session_state.demo_close_pair = (
                        chosen_reference,
                        demo_name
                    )

                    st.session_state.sim_elapsed = 0.0
                    st.session_state.history = {}
                    st.session_state.active_warning_pairs = set()
                    st.session_state.last_tick = time.monotonic()

                    add_event(
                        f"Synthetic close-approach demonstration started "
                        f"for {chosen_reference}. Initial separation: "
                        f"{DEMO_INITIAL_SEPARATION_KM:.1f} km. "
                        f"Closing speed: {closing_speed:.3f} km/s",
                        "WARNING"
                    )

                else:

                    st.error(
                        "Cannot start demo because reference velocity is zero."
                    )

        else:

            st.warning(
                "SYNTHETIC CLOSE-APPROACH DEMONSTRATION ACTIVE"
            )

            st.write(
                f"Reference: "
                f"{st.session_state.demo_close_reference}"
            )

            st.write(
                f"Closing speed: "
                f"{st.session_state.demo_closing_speed:.3f} km/s"
            )

            if st.button(
                "↻ RESET TO ORIGINAL SATELLITE MONITORING",
                key="reset_demo_close",
                use_container_width=True
            ):

                st.session_state.demo_close_active = False
                st.session_state.demo_close_pair = None
                st.session_state.demo_close_reference = None
                st.session_state.demo_close_direction = None

                st.session_state.demo_close_start_separation = (
                    DEMO_INITIAL_SEPARATION_KM
                )

                st.session_state.demo_closing_speed = 0.10

                st.session_state.sim_elapsed = 0.0
                st.session_state.history = {}
                st.session_state.active_warning_pairs = set()
                st.session_state.last_tick = time.monotonic()

                add_event(
                    "Synthetic close-approach demonstration stopped. "
                    "Original EKF monitoring restored.",
                    "CLEAR"
                )

                st.rerun()

    # --------------------------------------------------------
    # APPLY INDIVIDUAL VELOCITY MODIFICATIONS
    # --------------------------------------------------------

    initial_simulated_states = {}
    modified_satellites = set()

    for satellite, (r, v) in aligned_states.items():

        adjusted_v = (
            v * velocity_factors[satellite]
        )

        if abs(velocity_factors[satellite] - 1.0) > 0.005:

            modified_satellites.add(satellite)

        initial_simulated_states[satellite] = (
            r.copy(),
            adjusted_v.copy()
        )

    # --------------------------------------------------------
    # PROPAGATE REAL SATELLITES
    # --------------------------------------------------------

    current_states = {}

    for satellite, (r, v) in initial_simulated_states.items():

        current_r, current_v = propagate(
            r,
            v,
            elapsed
        )

        current_states[satellite] = (
            current_r,
            current_v
        )

    # --------------------------------------------------------
    # ADD SYNTHETIC COMPANION FOR CLOSE-APPROACH DEMO
    # --------------------------------------------------------

    if st.session_state.demo_close_active:

        reference_name = (
            st.session_state.demo_close_reference
        )

        if reference_name in current_states:

            reference_r, reference_v = (
                current_states[reference_name]
            )

            direction = np.array(
                st.session_state.demo_close_direction,
                dtype=float
            )

            direction_norm = np.linalg.norm(direction)

            if direction_norm > 0:

                direction = direction / direction_norm

                initial_separation = (
                    st.session_state.demo_close_start_separation
                )

                closing_speed = (
                    st.session_state.demo_closing_speed
                )

                signed_separation = (
                    initial_separation - closing_speed * elapsed
                )

                demo_r = (
                    reference_r + signed_separation * direction
                )

                demo_v = (
                    reference_v - closing_speed * direction
                )

                demo_name = (
                    "SIM-DEMO-" + reference_name
                )

                current_states[demo_name] = (
                    demo_r,
                    demo_v
                )

    # --------------------------------------------------------
    # UPDATE MOVEMENT HISTORY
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
    # AUTOMATIC CLOSE-APPROACH SEARCH
    # --------------------------------------------------------

    approaches, trajectories, velocity_trajectories = (
        calculate_close_approaches(current_states)
    )

    warnings = [
        item for item in approaches
        if item["Status"] == "WARNING"
    ]

    new_warning_pairs = {
        (item["Satellite A"], item["Satellite B"])
        for item in warnings
    }

    old_warning_pairs = (
        st.session_state.active_warning_pairs
    )

    for pair in new_warning_pairs - old_warning_pairs:

        item = next(
            result for result in warnings
            if (
                result["Satellite A"],
                result["Satellite B"]
            ) == pair
        )

        add_event(
            f"Predicted close approach: {pair[0]} / {pair[1]}; "
            f"minimum separation "
            f"{item['Minimum Separation (km)']:.2f} km",
            "WARNING"
        )

    for pair in old_warning_pairs - new_warning_pairs:

        add_event(
            f"Close-approach warning cleared: {pair[0]} / {pair[1]}",
            "CLEAR"
        )

    st.session_state.active_warning_pairs = (
        new_warning_pairs
    )

    # --------------------------------------------------------
    # REAL ANOMALIES + SIMULATED ANOMALIES
    # --------------------------------------------------------

    anomaly_info = detect_anomalies(
        latest,
        anomalies
    )

    real_anomaly_satellites = set(
        anomaly_info.keys()
    )

    anomaly_satellites = set(
        real_anomaly_satellites
    )

    anomaly_satellites.update(
        modified_satellites
    )

    if (
        st.session_state.demo_anomaly_active
        and st.session_state.demo_anomaly_satellite
    ):

        anomaly_satellites.add(
            st.session_state.demo_anomaly_satellite
        )

    # --------------------------------------------------------
    # ACTIVESENSE PRIORITY ENGINE
    # --------------------------------------------------------

    pos_unc_col = find_column(
        latest,
        ["Position_Uncertainty_km", "Position_Uncertainty"]
    )

    vel_unc_col = find_column(
        latest,
        ["Velocity_Uncertainty_km_s", "Velocity_Uncertainty"]
    )

    priority_rows = []

    for satellite, row in latest.iterrows():

        satellite = str(satellite)

        pos_unc = numeric_value(
            row,
            [pos_unc_col] if pos_unc_col else []
        )

        vel_unc = numeric_value(
            row,
            [vel_unc_col] if vel_unc_col else []
        )

        pos_unc = pos_unc if pos_unc is not None else 0.0
        vel_unc = vel_unc if vel_unc is not None else 0.0

        real_anomaly = (
            satellite in real_anomaly_satellites
        )

        simulated_anomaly = (
            satellite in modified_satellites
            or (
                st.session_state.demo_anomaly_active
                and satellite == st.session_state.demo_anomaly_satellite
            )
        )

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

        if real_anomaly:
            score += 30

        if simulated_anomaly:
            score += 30

        if close_warning:
            score += 50

        priority = (
            "HIGH" if score >= 50
            else "MEDIUM" if score >= 20
            else "LOW"
        )

        if close_warning:

            recommendation = (
                "Prioritize both satellites; urgent tracking"
            )

            sensor_recommendation = (
                "Radar + optical follow-up"
            )

        elif simulated_anomaly or real_anomaly:

            recommendation = (
                "Investigate velocity deviation with additional observation"
            )

            sensor_recommendation = (
                "Radar and optical confirmation"
            )

        elif pos_unc > 0.5:

            recommendation = (
                "Reduce position uncertainty"
            )

            sensor_recommendation = (
                "Additional radar/LiDAR observation"
            )

        else:

            recommendation = (
                "Continue routine monitoring"
            )

            sensor_recommendation = (
                "Routine observation"
            )

        priority_rows.append({

            "Satellite": satellite,

            "Position uncertainty (km)": pos_unc,

            "Velocity uncertainty (km/s)": vel_unc,

            "Real anomaly": (
                "YES" if real_anomaly else "NO"
            ),

            "Simulated anomaly": (
                "YES" if simulated_anomaly else "NO"
            ),

            "Close approach": (
                "YES" if close_warning else "NO"
            ),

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
        ).reset_index(drop=True)

        # Add next-observation scheduling
        priority_df = update_observation_schedule(
            priority_df
        )

    # --------------------------------------------------------
    # MAIN METRICS
    # --------------------------------------------------------

    st.markdown("---")

    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric(
        "TRACKED SATELLITES",
        len(satellite_names)
    )

    m2.metric(
        "PREDICTED PAIRS",
        len(approaches)
    )

    m3.metric(
        "REAL ANOMALIES",
        len(real_anomaly_satellites)
    )

    m4.metric(
        "CLOSE-APPROACH WARNINGS",
        len(warnings)
    )

    m5.metric(
        "HIGH PRIORITY",
        int(
            (priority_df["Priority"] == "HIGH").sum()
        ) if not priority_df.empty else 0
    )

    # --------------------------------------------------------
    # AUTOMATIC THREAT MONITORING
    # --------------------------------------------------------

    st.subheader("⚠️ Automatic threat monitoring")

    if warnings:

        for item in warnings:

            demo_pair = st.session_state.demo_close_pair

            is_demo = (
                st.session_state.demo_close_active
                and demo_pair is not None
                and set(demo_pair) == {
                    item["Satellite A"],
                    item["Satellite B"]
                }
            )

            label = (
                "SIMULATED DEMO WARNING"
                if is_demo
                else "AUTOMATIC WARNING"
            )

            st.error(
                f"**{label}** · "
                f"{item['Satellite A']} ↔ {item['Satellite B']}  \n"
                f"Current separation: "
                f"{item['Current Separation (km)']:.3f} km  \n"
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
    # SYNTHETIC DEMONSTRATION MONITOR
    # --------------------------------------------------------

    if (
        st.session_state.demo_close_active
        and st.session_state.demo_close_pair
    ):

        pair = st.session_state.demo_close_pair

        if pair[0] in current_states and pair[1] in current_states:

            r_a, v_a = current_states[pair[0]]
            r_b, v_b = current_states[pair[1]]

            current_distance = float(
                np.linalg.norm(r_b - r_a)
            )

            relative_velocity = v_b - v_a

            if current_distance > 0:

                closing_speed_now = -float(
                    np.dot(
                        r_b - r_a,
                        relative_velocity
                    ) / current_distance
                )

            else:
                closing_speed_now = 0.0

            demo_a, demo_b, demo_c = st.columns(3)

            demo_a.metric(
                "DEMO CURRENT SEPARATION",
                f"{current_distance:.3f} km"
            )

            demo_b.metric(
                "CURRENT CLOSING SPEED",
                f"{closing_speed_now:.4f} km/s"
            )

            demo_c.metric(
                "SIMULATION ELAPSED",
                f"{elapsed:.1f} s"
            )

            st.info(
                "The synthetic companion is separate from the original "
                "EKF data. Its relative position changes with simulation "
                "time, and the automatic close-approach predictor "
                "checks its future separation."
            )

    # --------------------------------------------------------
    # ANOMALY DISPLAY
    # --------------------------------------------------------

    if real_anomaly_satellites:

        for satellite in sorted(real_anomaly_satellites):

            st.error(
                f"REAL DATA ANOMALY: {satellite} — "
                f"{anomaly_info.get(satellite, 'Anomaly detected')}"
            )

    elif not modified_satellites and not st.session_state.demo_anomaly_active:

        st.success(
            "No real anomalies detected using the configured "
            "error and uncertainty thresholds."
        )

    if modified_satellites:

        for satellite in sorted(modified_satellites):

            st.warning(
                f"SIMULATED VELOCITY ANOMALY: {satellite}. "
                "Its velocity differs from the original EKF state."
            )

    if st.session_state.demo_anomaly_active:

        st.warning(
            "SIMULATED ANOMALY ALERT: "
            f"{st.session_state.demo_anomaly_satellite}"
        )

    # --------------------------------------------------------
    # MAIN TABS
    # --------------------------------------------------------

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🌍 ORBIT VIEW",
        "📡 MULTI-SENSOR",
        "🧠 ACTIVESENSE",
        "⚠️ COLLISION PREDICTION",
        "📜 EVENT TIMELINE"
    ])

    # ========================================================
    # TAB 1: 3D ORBIT VIEW
    # ========================================================

    with tab1:

        st.subheader("Live 3D satellite movement")

        fig = go.Figure()

        u = np.linspace(0, 2*np.pi, 50)
        v_grid = np.linspace(0, np.pi, 30)

        x = EARTH_RADIUS * np.outer(
            np.cos(u),
            np.sin(v_grid)
        )

        y = EARTH_RADIUS * np.outer(
            np.sin(u),
            np.sin(v_grid)
        )

        z = EARTH_RADIUS * np.outer(
            np.ones_like(u),
            np.cos(v_grid)
        )

        fig.add_trace(go.Surface(
            x=x,
            y=y,
            z=z,
            colorscale="Blues",
            opacity=0.75,
            showscale=False,
            name="Earth"
        ))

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

        for satellite, trajectory in trajectories.items():

            fig.add_trace(go.Scatter3d(
                x=trajectory[:, 0],
                y=trajectory[:, 1],
                z=trajectory[:, 2],
                mode="lines",
                name=f"{satellite} predicted path",
                line=dict(width=3, dash="dash")
            ))

        for satellite, (r, velocity) in current_states.items():

            fig.add_trace(go.Scatter3d(
                x=[r[0]],
                y=[r[1]],
                z=[r[2]],
                mode="markers+text",
                text=[satellite],
                textposition="top center",
                name=satellite,
                marker=dict(
                    size=9 if satellite.startswith("SIM-DEMO-") else 7
                )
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
            margin=dict(
                l=0,
                r=0,
                t=20,
                b=0
            ),
            legend=dict(orientation="h")
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="moving_orbit_plot"
        )

        st.caption(
            "Solid lines show recorded dashboard trails. "
            "Dashed lines show predicted two-body trajectories. "
            "SIM-DEMO satellites are synthetic demonstration objects."
        )

        state_rows = []

        for satellite, (r, velocity) in current_states.items():

            state_rows.append({

                "Satellite": satellite,

                "X (km)": round(r[0], 3),

                "Y (km)": round(r[1], 3),

                "Z (km)": round(r[2], 3),

                "Speed (km/s)": round(
                    np.linalg.norm(velocity),
                    5
                ),

                "Velocity multiplier": velocity_factors.get(
                    satellite,
                    1.0
                ),

                "State type": (
                    "SYNTHETIC DEMO"
                    if satellite.startswith("SIM-DEMO-")
                    else "EKF / SIMULATED"
                )

            })

        st.dataframe(
            pd.DataFrame(state_rows),
            use_container_width=True,
            hide_index=True
        )

    # ========================================================
    # TAB 2: MULTI-SENSOR
    # ========================================================

    with tab2:

        st.subheader("Radar · LiDAR · Optical monitoring")

        selected_satellite = st.selectbox(
            "Select satellite",
            satellite_names,
            key="sensor_satellite"
        )

        sensor_row = get_sensor_record(
            sensors,
            latest,
            selected_satellite
        )

        if sensor_row is None:

            st.warning(
                "No sensor record found for this satellite."
            )

        else:

            sensor_fields = [

                (
                    "LiDAR range",
                    ["LiDAR_Range_km", "Lidar_Range_km", "Lidar_Range"],
                    "km"
                ),

                (
                    "Radar range",
                    ["Radar_Range_km", "Radar_Range"],
                    "km"
                ),

                (
                    "Radar radial velocity",
                    [
                        "Radar_Radial_Velocity_km_s",
                        "Radar_Radial_Velocity"
                    ],
                    "km/s"
                ),

                (
                    "Optical azimuth",
                    ["Optical_Azimuth_deg", "Azimuth_deg"],
                    "degrees"
                ),

                (
                    "Optical elevation",
                    ["Optical_Elevation_deg", "Elevation_deg"],
                    "degrees"
                )

            ]

            cols = st.columns(3)

            for index, (label, candidates, unit) in enumerate(sensor_fields):

                value = numeric_value(
                    sensor_row,
                    candidates
                )

                with cols[index % 3]:

                    st.metric(
                        label,
                        f"{value:.5f} {unit}"
                        if value is not None
                        else "N/A"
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
            "Sensor readings are source CSV values. "
            "They are not recalculated by the demonstration."
        )

    # ========================================================
    # TAB 3: ACTIVESENSE
    # ========================================================

    with tab3:

        st.subheader("🧠 ActiveSense decision engine")

        st.write(
            "ActiveSense ranks satellites using tracking uncertainty, "
            "anomaly status and predicted close approaches. "
            "It also calculates when each satellite should be checked again."
        )

        if not priority_df.empty:

            st.markdown("### Satellite priority and observation schedule")

            st.dataframe(
                priority_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("---")
            st.markdown("### Individual satellite schedules")

            for _, row in priority_df.iterrows():

                with st.container(border=True):

                    st.markdown(
                        f"#### 🛰️ {row['Satellite']}"
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Priority",
                        row["Priority"]
                    )

                    c2.metric(
                        "Next observation in",
                        row["Countdown"]
                    )

                    c3.metric(
                        "Observation interval",
                        row["Observation interval"]
                    )

                    st.write(
                        f"**Next scheduled check:** "
                        f"{row['Next observation (UTC)']}"
                    )

                    st.write(
                        f"**Recommended sensor:** "
                        f"{row['Sensor recommendation']}"
                    )

                    st.write(
                        f"**Recommended action:** "
                        f"{row['Recommended action']}"
                    )

                    if row["Schedule status"] == "OBSERVATION DUE":

                        st.warning(
                            "Observation is due. The recommended "
                            "follow-up should now be performed."
                        )

                    else:

                        st.info(
                            "Observation scheduled."
                        )

        else:

            st.warning(
                "No ActiveSense priority records are available."
            )

        st.markdown("---")

        st.markdown("### ActiveSense scoring formula")

        st.latex(
            r"S = 30\min\left(\frac{\sigma_r}{1.0},1\right)"
            r"+20\min\left(\frac{\sigma_v}{0.01},1\right)"
            r"+30A+50C"
        )

        st.write(
            "A = 1 when a real or simulated anomaly is flagged. "
            "C = 1 when a satellite is part of a predicted "
            "close-approach warning."
        )

        st.markdown("### Next observation scheduling rules")

        schedule_rules = pd.DataFrame([
            {
                "Condition": "Close-approach warning",
                "Next observation": "2 minutes"
            },
            {
                "Condition": "Real or simulated anomaly",
                "Next observation": "5 minutes"
            },
            {
                "Condition": "HIGH priority",
                "Next observation": "10 minutes"
            },
            {
                "Condition": "MEDIUM priority",
                "Next observation": "15 minutes"
            },
            {
                "Condition": "LOW priority",
                "Next observation": "30 minutes"
            }
        ])

        st.dataframe(
            schedule_rules,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "These are rule-based demonstration intervals. "
            "The scheduler creates reminders and recommendations; "
            "it does not automatically operate a physical sensor "
            "or collect a new measurement."
        )

    # ========================================================
    # TAB 4: COLLISION PREDICTION
    # ========================================================

    with tab4:

        st.subheader("Automatic future close-approach prediction")

        st.caption(
            f"Horizon: {PREDICTION_HORIZON_SECONDS / 60:.0f} minutes | "
            f"Step: {PREDICTION_STEP_SECONDS} seconds | "
            f"Warning threshold: {WARNING_DISTANCE_KM:.1f} km"
        )

        if approaches:

            approach_df = pd.DataFrame(
                approaches
            ).sort_values(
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

            pair_result = next(
                item for item in approaches
                if (
                    f"{item['Satellite A']} / {item['Satellite B']}"
                    == selected_pair
                )
            )

            a, b, c = st.columns(3)

            a.metric(
                "Current separation",
                f"{pair_result['Current Separation (km)']:.3f} km"
            )

            b.metric(
                "Predicted minimum separation",
                f"{pair_result['Minimum Separation (km)']:.3f} km"
            )

            c.metric(
                "Time to closest approach",
                f"{pair_result['TCA (minutes)']:.2f} min"
            )

            a, b, c = st.columns(3)

            a.metric(
                "Current relative speed",
                f"{pair_result['Current Relative Speed (km/s)']:.5f} km/s"
            )

            b.metric(
                "Current closing speed",
                f"{pair_result['Current Closing Speed (km/s)']:.5f} km/s"
            )

            c.metric(
                "Relative speed at TCA",
                f"{pair_result['Relative Speed at TCA (km/s)']:.5f} km/s"
            )

            st.metric(
                "Prediction status",
                pair_result["Status"]
            )

            name_a = pair_result["Satellite A"]
            name_b = pair_result["Satellite B"]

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
                annotation_text="10 km warning threshold"
            )

            distance_fig.update_layout(
                title=f"Predicted separation: {name_a} / {name_b}",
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

            st.info(
                "At least two valid satellite states are required."
            )

        st.warning(
            "This is a two-body RK4 screening model. "
            "It does not include full orbital perturbations, "
            "covariance-based encounter uncertainty or collision "
            "probability. A warning is not proof of collision. "
            "Synthetic demo encounters are not real satellite threats."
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

                elif category == "OBSERVATION":
                    st.warning(message)

                else:
                    st.write(message)

        else:

            st.info("No mission events recorded yet.")

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    st.markdown("---")

    st.caption(
        "ORBITGUARD | Software-based Space Domain Awareness prototype | "
        "Two-body RK4 propagation | Simulated velocity changes | "
        "Rule-based ActiveSense observation scheduling | "
        "Controlled demonstrations are synthetic | "
        "Not an operational collision-avoidance system"
    )


# ============================================================
# 11. RUN DASHBOARD
# ============================================================

dashboard()
