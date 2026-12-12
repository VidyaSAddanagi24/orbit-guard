import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path

# ==========================================
# ORBITGUARD LIVE 3D VISUALIZATION
# ==========================================

PROJECT_FOLDER = Path(__file__).parent
CSV_FILE = PROJECT_FOLDER / "continuous_ekf_results.csv"

EARTH_RADIUS = 6371.0  # km
UPDATE_INTERVAL = 5000  # milliseconds

fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")

fig.suptitle(
    "ORBITGUARD - Continuous EKF Satellite Tracking",
    fontsize=15
)

# ==========================================
# EARTH SPHERE
# ==========================================

u = np.linspace(0, 2 * np.pi, 60)
v = np.linspace(0, np.pi, 30)

earth_x = EARTH_RADIUS * np.outer(np.cos(u), np.sin(v))
earth_y = EARTH_RADIUS * np.outer(np.sin(u), np.sin(v))
earth_z = EARTH_RADIUS * np.outer(np.ones(np.size(u)), np.cos(v))

ax.plot_surface(
    earth_x,
    earth_y,
    earth_z,
    color="royalblue",
    alpha=0.65,
    linewidth=0
)

# ==========================================
# ORBIT AND SATELLITE MARKERS
# ==========================================

trajectory, = ax.plot(
    [], [], [],
    color="orange",
    linewidth=2,
    label="EKF Estimated Trajectory"
)

satellite_marker, = ax.plot(
    [], [], [],
    marker="o",
    color="red",
    markersize=9,
    linestyle="None",
    label="Latest EKF Position"
)

reference_marker, = ax.plot(
    [], [], [],
    marker="x",
    color="lime",
    markersize=9,
    linestyle="None",
    label="Latest Simulated Reference"
)

# ==========================================
# AXIS SETTINGS
# ==========================================

LIMIT = 12000

ax.set_xlim(-LIMIT, LIMIT)
ax.set_ylim(-LIMIT, LIMIT)
ax.set_zlim(-LIMIT, LIMIT)

ax.set_xlabel("X Position (km)")
ax.set_ylabel("Y Position (km)")
ax.set_zlabel("Z Position (km)")

ax.legend(loc="upper left")

ax.set_box_aspect((1, 1, 1))


# ==========================================
# UPDATE VISUALIZATION
# ==========================================

def update(frame):

    if not CSV_FILE.exists():
        ax.set_title("Waiting for EKF CSV data...")
        return trajectory, satellite_marker, reference_marker

    try:
        df = pd.read_csv(CSV_FILE)

        if df.empty:
            return trajectory, satellite_marker, reference_marker

        # Use only the selected satellite
        df = df[df["Satellite"] == "CALSPHERE 1"]

        if df.empty:
            return trajectory, satellite_marker, reference_marker

        # Estimated positions
        x = df["Estimated_X_km"].to_numpy()
        y = df["Estimated_Y_km"].to_numpy()
        z = df["Estimated_Z_km"].to_numpy()

        # Update trajectory
        trajectory.set_data_3d(x, y, z)

        # Latest estimated position
        satellite_marker.set_data_3d(
            [x[-1]], [y[-1]], [z[-1]]
        )

        # Reference position is not currently stored
        # in the continuous CSV, so don't plot it yet.
        reference_marker.set_data_3d([], [], [])

        latest_error = df["Position_Error_km"].iloc[-1]
        latest_time = df["Timestamp_UTC"].iloc[-1]

        ax.set_title(
            f"CALSPHERE 1 | Updates: {len(df)}\n"
            f"Position Error: {latest_error:.3f} km | "
            f"UTC: {latest_time}"
        )

    except (PermissionError, pd.errors.EmptyDataError):
        print("CSV is being updated. Retrying...")

    except Exception as error:
        print("Visualization error:", error)

    return trajectory, satellite_marker, reference_marker


# ==========================================
# START LIVE ANIMATION
# ==========================================

animation = FuncAnimation(
    fig,
    update,
    interval=UPDATE_INTERVAL,
    blit=False,
    cache_frame_data=False
)

print("========================================")
print("ORBITGUARD 3D VISUALIZATION")
print("========================================")
print("Reading:", CSV_FILE)
print("Refresh interval: 5 seconds")
print("Close the graph window to stop visualization.")

plt.show()
