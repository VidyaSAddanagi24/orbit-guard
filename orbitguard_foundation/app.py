
# Make package imports work when Streamlit runs this file directly.
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import numpy as np
import pandas as pd

from streamlit_autorefresh import st_autorefresh

from orbitguard.config import (
    SIMULATION_STEP_SECONDS,
    REFRESH_INTERVAL_MS,
    PREDICTION_HORIZON_MINUTES,
    PREDICTION_INTERVAL_SECONDS
)
from orbitguard.models import create_default_objects
from orbitguard.clock import SimulationClock
from orbitguard.sensors import generate_measurements
from orbitguard.fusion import fuse_measurements
from orbitguard.anomaly import detect_anomaly
from orbitguard.monitoring import create_event
from orbitguard.visualization import create_scene


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ORBITGUARD Mission Control",
    page_icon="🛰️",
    layout="wide"
)

st.title("🛰️ ORBITGUARD")
st.caption(
    "Space Domain Awareness | Low Earth Orbit Monitoring System"
)

st.markdown("""
<style>
.stApp {
    background-color: #07111f;
    color: white;
}
[data-testid="stMetric"] {
    background-color: #101f33;
    padding: 14px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "elapsed" not in st.session_state:
    st.session_state.elapsed = 0

if "running" not in st.session_state:
    st.session_state.running = False

if "events" not in st.session_state:
    st.session_state.events = []

if "anomaly_injection" not in st.session_state:
    st.session_state.anomaly_injection = False

if "speed" not in st.session_state:
    st.session_state.speed = 1

if "objects" not in st.session_state:
    st.session_state.objects = create_default_objects()


# --------------------------------------------------
# SIMULATION CLOCK AND CONTROLS
# --------------------------------------------------

st.subheader("Mission Control")

c1, c2, c3, c4 = st.columns(4)

if c1.button("▶ Start", use_container_width=True):
    st.session_state.running = True

if c2.button("⏸ Stop", use_container_width=True):
    st.session_state.running = False

if c3.button("↻ Reset", use_container_width=True):
    st.session_state.running = False
    st.session_state.elapsed = 0
    st.session_state.events = []

if c4.button("⚠ Inject Anomaly", use_container_width=True):
    st.session_state.anomaly_injection = (
        not st.session_state.anomaly_injection
    )

st.session_state.speed = st.select_slider(
    "Simulation speed",
    options=[1, 2, 5, 10],
    value=st.session_state.speed,
    format_func=lambda x: f"{x}x"
)

if st.session_state.running:
    st_autorefresh(
        interval=REFRESH_INTERVAL_MS,
        key="orbitguard_refresh"
    )

    st.session_state.elapsed += (
        SIMULATION_STEP_SECONDS * st.session_state.speed
    )

elapsed = st.session_state.elapsed

clock = SimulationClock(
    step_seconds=SIMULATION_STEP_SECONDS
)
clock.elapsed_seconds = elapsed

# Header metrics
m1, m2, m3, m4 = st.columns(4)

m1.metric("Simulation time", f"{elapsed} s")
m2.metric("Tracked objects", len(st.session_state.objects))
m3.metric(
    "Satellites",
    sum(o.object_type == "Satellite"
        for o in st.session_state.objects)
)
m4.metric(
    "Debris",
    sum(o.object_type == "Debris"
        for o in st.session_state.objects)
)

st.caption(
    f"Simulation clock: {clock.formatted_time()} | "
    f"Status: {'RUNNING' if st.session_state.running else 'STOPPED'}"
)


# --------------------------------------------------
# GENERATE SENSOR AND FUSION RESULTS
# --------------------------------------------------

results = {}

for index, obj in enumerate(st.session_state.objects):

    true_position, true_velocity = obj.state_at(elapsed)

    # Deterministic seed makes results reproducible
    rng = np.random.default_rng(
        1000 + index * 10000 + elapsed
    )

    measurements = generate_measurements(
        true_position,
        true_velocity,
        rng
    )

    fusion = fuse_measurements(measurements)

    observed_position = fusion["position_km"].copy()

    if (
        st.session_state.anomaly_injection
        and obj.object_id == "SYN-001"
    ):
        observed_position += np.array([15.0, 0.0, 0.0])

    anomaly = detect_anomaly(
        true_position,
        observed_position,
        fusion["position_sigma_km"]
    )

    results[obj.object_id] = {
        "object": obj,
        "true_position": true_position,
        "true_velocity": true_velocity,
        "measurements": measurements,
        "fusion": fusion,
        "observed_position": observed_position,
        "anomaly": anomaly
    }


# --------------------------------------------------
# MAIN DASHBOARD TABS
# --------------------------------------------------

tabs = st.tabs([
    "Mission Overview",
    "Live 3D Tracking",
    "Sensor Monitoring",
    "Sensor Fusion",
    "Anomaly Detection",
    "Simulation Clock",
    "Object Models",
    "Predictive Intelligence",
    "ActiveSense",
    "Event Timeline"
])


# --------------------------------------------------
# TAB 1: MISSION OVERVIEW
# --------------------------------------------------

with tabs[0]:

    st.subheader("Mission Overview")

    anomalies = [
        item for item in results.values()
        if item["anomaly"]["detected"]
    ]

    a, b, c = st.columns(3)

    a.metric("Objects monitored", len(results))
    b.metric("Active anomalies", len(anomalies))
    c.metric(
        "System state",
        "ALERT" if anomalies else "NOMINAL"
    )

    rows = []

    for item in results.values():
        obj = item["object"]
        position = item["true_position"]

        rows.append({
            "Object": obj.name,
            "Type": obj.object_type,
            "Altitude (km)": round(
                np.linalg.norm(position) - 6371, 2
            ),
            "X (km)": round(position[0], 2),
            "Y (km)": round(position[1], 2),
            "Z (km)": round(position[2], 2),
            "Priority": obj.priority,
            "Anomaly": item["anomaly"]["status"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# TAB 2: LIVE 3D TRACKING
# --------------------------------------------------

with tabs[1]:

    st.subheader("Live 3D Orbital Visualization")

    selected_name = st.selectbox(
        "Select object",
        [o.name for o in st.session_state.objects]
    )

    show_orbits = st.checkbox(
        "Show future orbit paths",
        value=True
    )

    fig = create_scene(
        st.session_state.objects,
        elapsed,
        trails=show_orbits
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    selected = next(
        o for o in st.session_state.objects
        if o.name == selected_name
    )

    position, velocity = selected.state_at(elapsed)

    st.write(f"### {selected.name} coordinates")

    x, y, z = st.columns(3)

    x.metric("X position", f"{position[0]:.2f} km")
    y.metric("Y position", f"{position[1]:.2f} km")
    z.metric("Z position", f"{position[2]:.2f} km")

    st.write(
        "Velocity vector (km/s):",
        np.round(velocity, 5)
    )

    st.write(
        "Altitude:",
        f"{np.linalg.norm(position) - 6371:.2f} km"
    )


# --------------------------------------------------
# TAB 3: SENSOR MONITORING
# --------------------------------------------------

with tabs[2]:

    st.subheader("Sensor Observation Centre")

    selected_id = st.selectbox(
        "Choose tracked object",
        list(results.keys()),
        key="sensor_object"
    )

    item = results[selected_id]
    measurements = item["measurements"]

    lidar = measurements["lidar"]
    radar = measurements["radar"]
    optical = measurements["optical"]

    s1, s2, s3 = st.columns(3)

    with s1:
        st.markdown("### LiDAR")
        st.metric(
            "Measured range",
            f"{lidar['range_km']:.3f} km"
        )
        st.metric(
            "Range noise",
            f"{lidar['sigma_km']:.3f} km"
        )
        st.success("Observation generated")

    with s2:
        st.markdown("### Radar")
        st.metric(
            "Measured range",
            f"{radar['range_km']:.3f} km"
        )
        st.metric(
            "Range rate",
            f"{radar['range_rate_km_s']:.5f} km/s"
        )
        st.metric(
            "Range noise",
            f"{radar['sigma_range_km']:.3f} km"
        )

    with s3:
        st.markdown("### Optical")
        st.metric(
            "Azimuth",
            f"{np.degrees(optical['azimuth_rad']):.3f}°"
        )
        st.metric(
            "Elevation",
            f"{np.degrees(optical['elevation_rad']):.3f}°"
        )
        st.metric(
            "Angular noise",
            f"{np.degrees(optical['sigma_angle_rad']):.3f}°"
        )

    st.info(
        "These are simulated observations from a virtual sensor station. "
        "The current model does not yet enforce sensor visibility or "
        "line-of-sight constraints."
    )


# --------------------------------------------------
# TAB 4: SENSOR FUSION
# --------------------------------------------------

with tabs[3]:

    st.subheader("Sensor Fusion Centre")

    selected_id = st.selectbox(
        "Select object for fusion",
        list(results.keys()),
        key="fusion_object"
    )

    item = results[selected_id]
    fusion = item["fusion"]

    f1, f2, f3 = st.columns(3)

    f1.metric(
        "Fused range",
        f"{fusion['fused_range_km']:.3f} km"
    )

    f2.metric(
        "Position uncertainty",
        f"{fusion['total_position_uncertainty_km']:.4f} km"
    )

    f3.metric(
        "LiDAR-Radar difference",
        f"{fusion['radar_lidar_difference_km']:.4f} km"
    )

    st.markdown("### Fused position estimate")

    fused_position = fusion["position_km"]

    st.write({
        "X (km)": round(float(fused_position[0]), 4),
        "Y (km)": round(float(fused_position[1]), 4),
        "Z (km)": round(float(fused_position[2]), 4)
    })

    st.markdown("### Sensor fusion process")

    st.write("""
    1. LiDAR provides a noisy range measurement.
    2. Radar provides range and range-rate measurements.
    3. Optical sensing provides azimuth and elevation.
    4. The range measurements are combined using inverse-variance weighting.
    5. The fused range and optical direction produce a 3D position estimate.
    """)

    st.success("Sensor fusion calculation completed")


# --------------------------------------------------
# TAB 5: ANOMALY DETECTION
# --------------------------------------------------

with tabs[4]:

    st.subheader("Anomaly Detection Centre")

    selected_id = st.selectbox(
        "Choose object",
        list(results.keys()),
        key="anomaly_object"
    )

    item = results[selected_id]
    anomaly = item["anomaly"]

    if anomaly["detected"]:
        st.error("ANOMALY DETECTED")
    else:
        st.success("NORMAL TRACKING")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Position residual",
        f"{anomaly['residual_distance_km']:.4f} km"
    )

    c2.metric(
        "Normalized residual",
        f"{anomaly['normalized_residual']:.3f}"
    )

    c3.metric(
        "Threshold",
        f"{anomaly['threshold']:.2f}"
    )

    st.write(anomaly["explanation"])

    st.write("Predicted position:")
    st.write(np.round(item["true_position"], 4))

    st.write("Observed position:")
    st.write(np.round(item["observed_position"], 4))

    st.caption(
        "The detector uses a simplified normalized residual threshold. "
        "It is not a trained manoeuvre classifier."
    )


# --------------------------------------------------
# TAB 6: SIMULATION CLOCK
# --------------------------------------------------

with tabs[5]:

    st.subheader("Simulation Clock")

    st.metric(
        "Elapsed simulation time",
        f"{elapsed} seconds"
    )

    st.metric(
        "Simulation time in minutes",
        f"{elapsed / 60:.2f} minutes"
    )

    st.metric(
        "Simulation timestamp",
        clock.formatted_time()
    )

    st.write(
        "Simulation speed:",
        f"{st.session_state.speed}x"
    )

    st.write(
        "Simulation status:",
        "RUNNING" if st.session_state.running else "STOPPED"
    )


# --------------------------------------------------
# TAB 7: OBJECT MODELS
# --------------------------------------------------

with tabs[6]:

    st.subheader("Satellite and Debris Catalogue")

    catalogue = []

    for obj in st.session_state.objects:

        position, velocity = obj.state_at(elapsed)

        catalogue.append({
            "Object ID": obj.object_id,
            "Name": obj.name,
            "Type": obj.object_type,
            "Altitude (km)": obj.altitude_km,
            "Inclination (deg)": obj.inclination_deg,
            "RAAN (deg)": obj.raan_deg,
            "Phase (deg)": obj.phase_deg,
            "Priority": obj.priority,
            "Position (km)": np.round(position, 2).tolist(),
            "Velocity (km/s)": np.round(velocity, 5).tolist()
        })

    st.dataframe(
        pd.DataFrame(catalogue),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# TAB 8: PREDICTIVE INTELLIGENCE
# --------------------------------------------------

with tabs[7]:

    st.subheader("Close-Approach Forecast")

    st.caption(
        f"Forecast horizon: {PREDICTION_HORIZON_MINUTES} minutes. "
        "This is a simplified synthetic screening calculation."
    )

    objects = st.session_state.objects

    forecast_rows = []

    future_times = np.arange(
        elapsed,
        elapsed + PREDICTION_HORIZON_MINUTES * 60 + 1,
        PREDICTION_INTERVAL_SECONDS
    )

    for i in range(len(objects)):

        for j in range(i + 1, len(objects)):

            obj_a = objects[i]
            obj_b = objects[j]

            distances = []

            for t in future_times:

                pos_a, _ = obj_a.state_at(t)
                pos_b, _ = obj_b.state_at(t)

                distances.append(
                    np.linalg.norm(pos_a - pos_b)
                )

            min_index = int(np.argmin(distances))
            min_distance = float(distances[min_index])

            forecast_rows.append({
                "Object A": obj_a.name,
                "Object B": obj_b.name,
                "Minimum separation (km)": round(
                    min_distance, 3
                ),
                "Forecast time (minutes)": round(
                    (future_times[min_index] - elapsed) / 60,
                    2
                )
            })

    forecast_df = pd.DataFrame(forecast_rows)

    if not forecast_df.empty:

        forecast_df = forecast_df.sort_values(
            "Minimum separation (km)"
        )

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Minimum separation is not collision probability. "
            "No covariance-based conjunction assessment is performed."
        )


# --------------------------------------------------
# TAB 9: ACTIVESENSE
# --------------------------------------------------

with tabs[8]:

    st.subheader("ActiveSense Observation Prioritization")

    st.write("""
    ActiveSense ranks objects for observation using a simple heuristic
    based on tracking uncertainty, proximity and object priority.
    """)

    active_rows = []

    for item in results.values():

        obj = item["object"]
        fusion = item["fusion"]

        priority_bonus = {
            "HIGH": 3,
            "MEDIUM": 2,
            "LOW": 1
        }.get(obj.priority, 1)

        uncertainty = fusion[
            "total_position_uncertainty_km"
        ]

        score = (
            priority_bonus * 10
            + uncertainty * 5
        )

        active_rows.append({
            "Object": obj.name,
            "Priority": obj.priority,
            "Uncertainty (km)": round(uncertainty, 4),
            "ActiveSense score": round(score, 3)
        })

    active_df = pd.DataFrame(active_rows).sort_values(
        "ActiveSense score",
        ascending=False
    )

    st.dataframe(
        active_df,
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Observation ranking generated. "
        "This version ranks observations but does not command real sensors."
    )


# --------------------------------------------------
# TAB 10: EVENT TIMELINE
# --------------------------------------------------

with tabs[9]:

    st.subheader("Mission Event Timeline")

    if st.button("Record current system status"):

        for item in results.values():

            if item["anomaly"]["detected"]:

                event = create_event(
                    item["object"].name,
                    "ANOMALY",
                    item["anomaly"]["explanation"],
                    "WARNING"
                )

                st.session_state.events.append(event)

        if not any(
            item["anomaly"]["detected"]
            for item in results.values()
        ):

            st.session_state.events.append(
                create_event(
                    "SYSTEM",
                    "STATUS",
                    "All monitored objects within configured threshold.",
                    "INFO"
                )
            )

    if st.session_state.events:

        st.dataframe(
            pd.DataFrame(
                st.session_state.events
            ),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No events recorded yet. "
            "Use the Record current system status button."
        )

    if st.button("Clear event history"):
        st.session_state.events = []
        st.rerun()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ORBITGUARD | Synthetic LEO Space Domain Awareness Prototype | "
    "Team 4Flaps"
)
