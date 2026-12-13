import time
from datetime import datetime, timezone
import streamlit as st

def initialize_clock() -> None:
    if "sim_elapsed_s" not in st.session_state:
        st.session_state.sim_elapsed_s = 0.0
    if "sim_running" not in st.session_state:
        st.session_state.sim_running = False
    if "sim_speed" not in st.session_state:
        st.session_state.sim_speed = 10.0
    if "last_wall_time" not in st.session_state:
        st.session_state.last_wall_time = time.time()
    if "sim_epoch" not in st.session_state:
        st.session_state.sim_epoch = datetime.now(timezone.utc)

def update_clock() -> None:
    now = time.time()
    previous = st.session_state.last_wall_time
    wall_delta = max(0.0, now - previous)

    if st.session_state.sim_running:
        st.session_state.sim_elapsed_s += wall_delta * st.session_state.sim_speed

    st.session_state.last_wall_time = now
