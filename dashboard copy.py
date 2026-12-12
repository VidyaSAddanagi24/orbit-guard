
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from pathlib import Path
from datetime import datetime, timezone

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ORBITGUARD | Mission Control",
    page_icon="🛰️",
    layout="wide"
)

FOLDER = Path(__file__).parent

EKF_FILE = FOLDER / "continuous_ekf_results.csv"
SCHEDULE_FILE = FOLDER / "activesense_schedule.csv"
ANOMALY_FILE = FOLDER / "anomaly_results.csv"
CLOSE_FILE = FOLDER / "close_approach_results.csv"

SATELLITES = [
    "CALSPHERE 1",
    "CALSPHERE 2",
    "CALSPHERE 4A",
    "LCS 1",
    "TEMPSAT 1"
]

# =====================================================
# 2. SESSION STATE
# =====================================================

defaults = {
    "scenario": "NORMAL",
    "anomaly_satellite": None,
    "uncertain_satellite": None,
    "close_satellite_a": "CALSPHERE 1",
    "close_satellite_b": "TEMPSAT 1",
    "close_distance": 15.0,
    "event_log": [
        "ORBITGUARD monitoring system initialized."
    ]
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def log_event(message):
    timestamp = datetime.now(timezone.utc).strftime(
        "%H:%M:%S UTC"
    )

    st.session_state.event_log.insert(
        0, f"[{timestamp}] {message}"
    )

    st.session_state.event_log = (
        st.session_state.event_log[:30]
    )


def reset_scenarios():
    st.session_state.scenario = "NORMAL"
    st.session_state.anomaly_satellite = None
    st.session_state.uncertain_satellite = None
    st.session_state.close_distance = 15.0

    log_event("All demonstration scenarios reset.")
    

# =====================================================
# 3. DARK MISSION CONTROL DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #07111f;
    color: #e6edf7;
}

[data-testid="stMetric"] {
    background: #102039;
    padding: 15px;
    border: 1px solid #28405c;
    border-radius: 12px;
}

section[data-testid="stSidebar"] {
    background-color: #0b192b;
}

h1, h2, h3 {
    color: #e5f1ff;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: bold;
    min-height: 42px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. DATA LOADING
# =====================================================

def load_csv(path):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception as error:
        st.error(f"Could not read {path.name}: {error}")
        return pd.DataFrame()


def latest_records(data):

    if data.empty or "Satellite" not in data.columns:
        return pd.DataFrame()

    data = data.copy()

    if "Timestamp_UTC" in data.columns:
        data["Timestamp_UTC"] = pd.to_datetime(
            data["Timestamp_UTC"],
            errors="coerce",
            utc=True
        )

        data = data.sort_values("Timestamp_UTC")

    return data.groupby("Satellite").tail(1)


def find_column(data, possible_names):

    for name in possible_names:
        if name in data.columns:
            return name

    return None


def number(value, default=0.0):

    try:
        result = float(value)

        if np.isfinite(result):
            return result

    except (TypeError, ValueError):
        pass

    return default


# =====================================================
# 5. HEADER
# =====================================================

st.title("🛰️ ORBITGUARD")
st.subheader("SPACE DOMAIN AWARENESS | MISSION CONTROL")

st.caption(
    "MULTI-SATELLITE TRACKING | EKF | ANOMALY MONITORING "
    "| CLOSE-APPROACH ANALYSIS | ACTIVESENSE"
)

st.divider()


# =====================================================
# 6. LOAD CURRENT DATA
# =====================================================

ekf = load_csv(EKF_FILE)
schedule = load_csv(SCHEDULE_FILE)
anomaly_data = load_csv(ANOMALY_FILE)
close_data = load_csv(CLOSE_FILE)

latest_ekf = latest_records(ekf)
latest_anomaly = latest_records(anomaly_data)

# Find EKF columns
position_col = find_column(
    latest_ekf,
    ["Position_Uncertainty_km"]
)

velocity_col = find_column(
    latest_ekf,
    ["Velocity_Uncertainty_km_s"]
)

error_col = find_column(
    latest_ekf,
    ["Position_Error_km"]
)

velocity_error_col = find_column(
    latest_ekf,
    ["Velocity_Error_km_s"]
)

x_col = find_column(
    latest_ekf,
    [
        "Estimated_X_km",
        "X_Estimated_km",
        "X_Est_km",
        "X_km"
    ]
)

y_col = find_column(
    latest_ekf,
    [
        "Estimated_Y_km",
        "Y_Estimated_km",
        "Y_Est_km",
        "Y_km"
    ]
)

z_col = find_column(
    latest_ekf,
    [
        "Estimated_Z_km",
        "Z_Estimated_km",
        "Z_Est_km",
        "Z_km"
    ]
)


# =====================================================
# 7. SIDEBAR - SCENARIO CONTROLS
# =====================================================

st.sidebar.title("🎮 MISSION CONTROLS")

st.sidebar.caption(
    "Manually trigger demonstration scenarios."
)

st.sidebar.divider()

st.sidebar.subheader("1. Normal Operations")

if st.sidebar.button(
    "▶ NORMAL OPERATIONS",
    use_container_width=True
):
    reset_scenarios()

st.sidebar.divider()

st.sidebar.subheader("2. Tracking Uncertainty")

uncertainty_target = st.sidebar.selectbox(
    "Select satellite",
    SATELLITES,
    key="uncertainty_selector"
)

if st.sidebar.button(
    "Increase Uncertainty",
    use_container_width=True
):

    st.session_state.scenario = "UNCERTAINTY"

    st.session_state.uncertain_satellite = (
        uncertainty_target
    )

    log_event(
        f"Tracking uncertainty demonstration activated "
        f"for {uncertainty_target}."
    )

st.sidebar.divider()

st.sidebar.subheader("3. Anomaly Simulation")

anomaly_target = st.sidebar.selectbox(
    "Select affected satellite",
    SATELLITES,
    key="anomaly_selector"
)

if st.sidebar.button(
    "🚨 INJECT ANOMALY",
    type="primary",
    use_container_width=True
):

    st.session_state.scenario = "ANOMALY"

    st.session_state.anomaly_satellite = anomaly_target

    log_event(
        f"SIMULATED ANOMALY injected into {anomaly_target}."
    )

st.sidebar.divider()

st.sidebar.subheader("4. Close-Approach Simulation")

satellite_a = st.sidebar.selectbox(
    "Satellite A",
    SATELLITES,
    index=0,
    key="close_a"
)

satellite_b = st.sidebar.selectbox(
    "Satellite B",
    SATELLITES,
    index=4,
    key="close_b"
)

if satellite_a == satellite_b:
    st.sidebar.warning(
        "Choose two different satellites."
    )

else:

    if st.sidebar.button(
        "⚠ SIMULATE CLOSE APPROACH",
        type="primary",
        use_container_width=True
    ):

        st.session_state.scenario = "CLOSE_APPROACH"

        st.session_state.close_satellite_a = satellite_a
        st.session_state.close_satellite_b = satellite_b

        st.session_state.close_distance = 15.0

        log_event(
            f"SIMULATED CLOSE APPROACH initiated: "
            f"{satellite_a} and {satellite_b}."
        )

if st.sidebar.button(
    "Clear Close-Approach Warning",
    use_container_width=True
):

    if st.session_state.scenario == "CLOSE_APPROACH":

        st.session_state.scenario = "NORMAL"
        st.session_state.close_distance = 15.0

        log_event(
            "Close-approach demonstration cleared."
        )

st.sidebar.divider()

if st.sidebar.button(
    "RESET ALL SCENARIOS",
    use_container_width=True
):
    reset_scenarios()


# =====================================================
# 8. SCENARIO STATE
# =====================================================

scenario = st.session_state.scenario

injected_anomaly = st.session_state.anomaly_satellite
injected_uncertainty = st.session_state.uncertain_satellite

close_a = st.session_state.close_satellite_a
close_b = st.session_state.close_satellite_b


# =====================================================
# 9. LIVE MONITORING
# =====================================================

@st.fragment(run_every=5)
def monitoring_panel():

    # Reload CSV files every refresh
    current_ekf = latest_records(load_csv(EKF_FILE))
    current_anomaly = latest_records(load_csv(ANOMALY_FILE))
    current_close = load_csv(CLOSE_FILE)

    if current_ekf.empty:

        st.warning(
            "Waiting for EKF records. "
            "Check continuous_ekf_results.csv."
        )

        return

    # =============================================
    # DETERMINE CURRENT ALERTS
    # =============================================

    anomaly_count = 0

    if "Status" in current_anomaly.columns:

        anomaly_count = int(
            (
                current_anomaly["Status"]
                .astype(str)
                .str.upper() == "ANOMALY"
            ).sum()
        )

    real_close_warning = False

    separation_col = find_column(
        current_close,
        [
            "Minimum_Separation_km",
            "Min_Separation_km",
            "Minimum_Distance_km",
            "Closest_Approach_km"
        ]
    )

    if separation_col and not current_close.empty:

        real_close_warning = bool(
            (
                pd.to_numeric(
                    current_close[separation_col],
                    errors="coerce"
                ) < 10.0
            ).any()
        )

    # Add manually injected demonstration events
    if st.session_state.scenario == "ANOMALY":
        anomaly_count = max(anomaly_count, 1)

    close_active = (
        st.session_state.scenario == "CLOSE_APPROACH"
    )

    close_warning_count = (
        1 if close_active or real_close_warning else 0
    )

    # =============================================
    # TOP STATUS CARDS
    # =============================================

    st.header("MISSION OVERVIEW")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "SATELLITES TRACKED",
        current_ekf["Satellite"].nunique()
    )

    c2.metric(
        "ANOMALIES",
        anomaly_count
    )

    c3.metric(
        "CLOSE-APPROACH ALERTS",
        close_warning_count
    )

    c4.metric(
        "EKF RECORDS",
        len(load_csv(EKF_FILE))
    )

    st.divider()

    # =============================================
    # CURRENT SCENARIO INDICATOR
    # =============================================

    st.subheader("CURRENT SIMULATION STATUS")

    if st.session_state.scenario == "NORMAL":

        st.success("NORMAL OPERATIONS — No demonstration event injected.")

    elif st.session_state.scenario == "UNCERTAINTY":

        st.warning(
            f"TRACKING UNCERTAINTY INCREASED — "
            f"{st.session_state.uncertain_satellite}"
        )

    elif st.session_state.scenario == "ANOMALY":

        st.error(
            f"SIMULATED ANOMALY DETECTED — "
            f"{st.session_state.anomaly_satellite}"
        )

    elif st.session_state.scenario == "CLOSE_APPROACH":

        st.error(
            f"SIMULATED CLOSE-APPROACH WARNING — "
            f"{st.session_state.close_satellite_a} / "
            f"{st.session_state.close_satellite_b}"
        )

    st.divider()

    # =============================================
    # SATELLITE TELEMETRY
    # =============================================

    st.header("📡 SATELLITE TELEMETRY")

    satellite_list = [
        name for name in SATELLITES
        if name in current_ekf["Satellite"].values
    ]

    if not satellite_list:
        st.warning("No matching satellite records.")
        return

    selected = st.selectbox(
        "Select satellite to inspect",
        satellite_list,
        key="telemetry_satellite"
    )

    selected_data = current_ekf[
        current_ekf["Satellite"] == selected
    ]

    row = selected_data.iloc[0]

    position_uncertainty = number(
        row.get("Position_Uncertainty_km", 0)
    )

    velocity_uncertainty = number(
        row.get("Velocity_Uncertainty_km_s", 0)
    )

    position_error = number(
        row.get("Position_Error_km", 0)
    )

    velocity_error = number(
        row.get("Velocity_Error_km_s", 0)
    )

    # Demonstration-only uncertainty multiplier
    if (
        st.session_state.scenario == "UNCERTAINTY"
        and selected == st.session_state.uncertain_satellite
    ):

        position_uncertainty *= 5
        velocity_uncertainty *= 5

    a, b, c, d = st.columns(4)

    a.metric(
        "POSITION UNCERTAINTY",
        f"{position_uncertainty:.4f} km"
    )

    b.metric(
        "VELOCITY UNCERTAINTY",
        f"{velocity_uncertainty:.6f} km/s"
    )

    c.metric(
        "POSITION ERROR",
        f"{position_error:.4f} km"
    )

    d.metric(
        "VELOCITY ERROR",
        f"{velocity_error:.6f} km/s"
    )

    if (
        st.session_state.scenario == "UNCERTAINTY"
        and selected == st.session_state.uncertain_satellite
    ):

        st.info(
            "Demonstration injection: displayed uncertainty "
            "is multiplied by 5. The original EKF CSV is unchanged."
        )

    # =============================================
    # ANOMALY STATUS
    # =============================================

    st.subheader("ANOMALY MONITOR")

    actual_status = "UNKNOWN"

    if (
        not current_anomaly.empty
        and "Status" in current_anomaly.columns
    ):

        matching = current_anomaly[
            current_anomaly["Satellite"] == selected
        ]

        if not matching.empty:
            actual_status = str(
                matching.iloc[-1]["Status"]
            ).upper()

    if (
        st.session_state.scenario == "ANOMALY"
        and selected == st.session_state.anomaly_satellite
    ):

        st.error(
            "ANOMALY — SIMULATED DEMONSTRATION EVENT"
        )

    elif actual_status == "ANOMALY":

        st.error("ANOMALY — Recorded by anomaly monitor")

    elif actual_status == "NORMAL":

        st.success("NORMAL — Latest anomaly-monitor result")

    else:

        st.info("No anomaly classification available.")

    # =============================================
    # CLOSE APPROACH PANEL
    # =============================================

    st.subheader("CLOSE-APPROACH MONITOR")

    if close_active:

        st.error("SIMULATED CLOSE-APPROACH EVENT")

        st.write(
            f"Satellite A: **{st.session_state.close_satellite_a}**"
        )

        st.write(
            f"Satellite B: **{st.session_state.close_satellite_b}**"
        )

        st.metric(
            "SIMULATED SEPARATION",
            f"{st.session_state.close_distance:.2f} km"
        )

        st.caption(
            "Demonstration-only separation value; "
            "not calculated from the real TLE trajectories."
        )

    elif real_close_warning:

        st.warning(
            "The existing close-approach results contain "
            "a pair below the 10 km screening threshold."
        )

    else:

        st.success(
            "No close-approach warnings in the current screening results."
        )

    st.divider()

    # =============================================
    # ACTIVESENSE PRIORITY
    # =============================================

    st.header("🧠 ACTIVESENSE OBSERVATION PRIORITY")

    results = []

    for _, satellite_row in current_ekf.iterrows():

        name = satellite_row["Satellite"]

        pos_unc = number(
            satellite_row.get("Position_Uncertainty_km", 0)
        )

        vel_unc = number(
            satellite_row.get("Velocity_Uncertainty_km_s", 0)
        )

        status = "UNKNOWN"

        match = current_anomaly[
            current_anomaly["Satellite"] == name
        ] if not current_anomaly.empty else pd.DataFrame()

        if not match.empty and "Status" in match.columns:
            status = str(match.iloc[-1]["Status"]).upper()

        close_warning = False

        if close_active and name in [close_a, close_b]:
            close_warning = True

        if (
            st.session_state.scenario == "ANOMALY"
            and name == injected_anomaly
        ):
            status = "ANOMALY"

        if (
            st.session_state.scenario == "UNCERTAINTY"
            and name == injected_uncertainty
        ):
            pos_unc *= 5
            vel_unc *= 5

        score = min(pos_unc * 30, 30)
        score += min(vel_unc / 0.01 * 20, 20)

        if status == "ANOMALY":
            score += 30

        if close_warning:
            score += 50

        priority = (
            "HIGH" if score >= 50
            else "MEDIUM" if score >= 20
            else "LOW"
        )

        results.append({
            "Satellite": name,
            "Anomaly": status,
            "Close Approach": (
                "WARNING" if close_warning else "NO"
            ),
            "Priority Score": round(score, 2),
            "Priority": priority
        })

    priority_df = pd.DataFrame(results)

    priority_df = priority_df.sort_values(
        "Priority Score",
        ascending=False
    ).reset_index(drop=True)

    priority_df.insert(
        0, "Rank", range(1, len(priority_df) + 1)
    )

    st.dataframe(
        priority_df,
        use_container_width=True,
        hide_index=True
    )

    if (
        st.session_state.scenario in
        ["UNCERTAINTY", "ANOMALY", "CLOSE_APPROACH"]
    ):

        st.info(
            "ActiveSense ranking includes demonstration scenario "
            "effects. These temporary values do not overwrite "
            "activesense_schedule.csv."
        )

    # =============================================
    # 3D EARTH AND SATELLITE POSITIONS
    # =============================================

    st.header("🌍 3D SATELLITE POSITION OVERVIEW")

    if all([x_col, y_col, z_col]):

        fig = go.Figure()

        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 30)

        radius = 6371

        earth_x = radius * np.outer(
            np.cos(u), np.sin(v)
        )

        earth_y = radius * np.outer(
            np.sin(u), np.sin(v)
        )

        earth_z = radius * np.outer(
            np.ones_like(u), np.cos(v)
        )

        fig.add_trace(go.Surface(
            x=earth_x,
            y=earth_y,
            z=earth_z,
            colorscale=[
                [0, "#123b68"],
                [1, "#2676a8"]
            ],
            showscale=False,
            opacity=0.85,
            name="Earth"
        ))

        for name in satellite_list:

            satellite_row = current_ekf[
                current_ekf["Satellite"] == name
            ]

            if satellite_row.empty:
                continue

            r = satellite_row.iloc[0]

            fig.add_trace(go.Scatter3d(
                x=[number(r[x_col])],
                y=[number(r[y_col])],
                z=[number(r[z_col])],
                mode="markers+text",
                marker=dict(size=7),
                text=[name],
                textposition="top center",
                name=name
            ))

        fig.update_layout(
            height=650,
            paper_bgcolor="#07111f",
            font=dict(color="white"),
            scene=dict(
                bgcolor="#07111f",
                xaxis_title="X (km)",
                yaxis_title="Y (km)",
                zaxis_title="Z (km)",
                aspectmode="data"
            ),
            margin=dict(l=0, r=0, t=10, b=10)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "Position coordinate columns were not identified. "
            "We'll connect the 3D view to your exact CSV schema."
        )

    # =============================================
    # EVENT LOG
    # =============================================

    st.header("📋 MISSION EVENT LOG")

    for event in st.session_state.event_log:

        st.text(event)

    st.caption(
        "Dashboard refresh: 5 seconds | "
        "EKF update interval: 60 seconds | "
        "TLE refresh interval: 30 minutes"
    )


# =====================================================
# 10. RUN MONITORING PANEL
# =====================================================

monitoring_panel()
