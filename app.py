import time
from datetime import timedelta

import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from orbitguard.clock import initialize_clock, update_clock
from orbitguard.config import APP_TITLE, EARTH_RADIUS_KM, OBJECTS
from orbitguard.orbital import state_for_object
from orbitguard.visualization import make_orbit_figure

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🛰️ ORBITGUARD + ActiveSense")
st.caption("Space Domain Awareness | Team 4Flaps | Foundation build")

initialize_clock()

# Update simulation time using real elapsed time since the previous rerun.
update_clock()

with st.sidebar:
    st.header("Simulation controls")

    speed = st.select_slider(
        "Simulation speed",
        options=[1, 5, 10, 30, 60, 120],
        value=10,
        help="Number of simulated seconds advanced per real second.",
    )
    st.session_state.sim_speed = float(speed)

    col_start, col_pause = st.columns(2)
    if col_start.button("▶ Start", use_container_width=True):
        st.session_state.sim_running = True
        st.session_state.last_wall_time = time.time()
        st.rerun()

    if col_pause.button("⏸ Pause", use_container_width=True):
        st.session_state.sim_running = False
        st.session_state.last_wall_time = time.time()
        st.rerun()

    if st.button("↺ Reset simulation", use_container_width=True):
        st.session_state.sim_running = False
        st.session_state.sim_elapsed_s = 0.0
        st.session_state.last_wall_time = time.time()
        st.rerun()

    st.divider()
    selected_name = st.selectbox(
        "Select orbital object",
        options=[obj.name for obj in OBJECTS],
        index=0,
    )

    st.info(
        "Foundation model: synthetic circular orbits. "
        "Real TLE/SGP4 propagation will be added in a later milestone."
    )

# Refresh only while the simulation is running.
if st.session_state.sim_running:
    st_autorefresh(interval=500, key="orbitguard_clock_refresh")

sim_elapsed = st.session_state.sim_elapsed_s
sim_epoch = st.session_state.sim_epoch
sim_datetime = sim_epoch + timedelta(seconds=sim_elapsed)

states = [state_for_object(obj, sim_elapsed) for obj in OBJECTS]
selected_state = next(s for s in states if s["name"] == selected_name)

# Top-level status metrics.
m1, m2, m3, m4 = st.columns(4)
m1.metric("Simulation status", "RUNNING" if st.session_state.sim_running else "PAUSED")
m2.metric("Simulation elapsed", f"{sim_elapsed:,.1f} s")
m3.metric("Simulation speed", f"{st.session_state.sim_speed:g}×")
m4.metric("Tracked objects", str(len(OBJECTS)))

st.caption(f"Simulation timestamp (UTC): {sim_datetime.strftime('%Y-%m-%d %H:%M:%S UTC')}")

left, right = st.columns([2.2, 1])

with left:
    st.subheader("Live orbital environment")
    figure = make_orbit_figure(
        objects=OBJECTS,
        elapsed_seconds=sim_elapsed,
        selected_name=selected_name,
        earth_radius_km=EARTH_RADIUS_KM,
    )
    st.plotly_chart(figure, use_container_width=True)

with right:
    st.subheader("Selected object")
    st.markdown(f"**{selected_state['name']}**")
    st.write(f"Object type: {selected_state['object_type']}")
    st.write(f"Orbit altitude: {selected_state['altitude_km']:,.1f} km")
    st.write(f"Orbital period: {selected_state['period_min']:,.2f} min")
    st.write("Position (km)")
    st.code(
        "x = {:+.3f}\ny = {:+.3f}\nz = {:+.3f}".format(
            *selected_state["position_km"]
        )
    )
    st.write("Velocity (km/s)")
    st.code(
        "vx = {:+.5f}\nvy = {:+.5f}\nvz = {:+.5f}".format(
            *selected_state["velocity_km_s"]
        )
    )

st.divider()
st.subheader("Object catalogue")

catalogue_rows = []
for state in states:
    catalogue_rows.append(
        {
            "Object ID": state["object_id"],
            "Name": state["name"],
            "Type": state["object_type"],
            "Altitude (km)": round(state["altitude_km"], 2),
            "Orbital period (min)": round(state["period_min"], 2),
            "Speed (km/s)": round(state["speed_km_s"], 4),
            "Model": "Synthetic circular two-body",
        }
    )

catalogue = pd.DataFrame(catalogue_rows)
st.dataframe(catalogue, use_container_width=True, hide_index=True)

with st.expander("Engineering notes — what this version does and does not do"):
    st.markdown(
        """
        **Implemented:** deterministic synthetic circular-orbit propagation,
        Earth-centred position/velocity calculation, a simulation clock,
        object selection and 3D visualization.

        **Not implemented yet:** TLE ingestion, SGP4, numerical perturbation
        models, sensor measurements, sensor fusion, EKF, conjunction
        probability, anomaly detection and ActiveSense scheduling.

        These are intentional next milestones. We will add them as tested
        modules rather than pretending the foundation already contains them.
        """
    )

st.caption("ORBITGUARD foundation build • Synthetic data only • Not for operational spaceflight decisions")
