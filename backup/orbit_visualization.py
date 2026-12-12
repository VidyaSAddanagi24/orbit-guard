import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: LOAD ORBITAL DATA

df = pd.read_csv("orbital_output.csv")

# STEP 2: CREATE 3D FIGURE

fig = plt.figure(figsize=(11, 9))
ax = fig.add_subplot(111, projection="3d")

# STEP 3: DRAW EARTH

earth_radius = 6371  # km

u = np.linspace(0, 2 * np.pi, 50)
v = np.linspace(0, np.pi, 50)

x = earth_radius * np.outer(np.cos(u), np.sin(v))
y = earth_radius * np.outer(np.sin(u), np.sin(v))
z = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))

ax.plot_surface(x, y, z, alpha=0.35)

# STEP 4: PLOT EACH SATELLITE ORBIT

for satellite_name in df["Satellite"].unique():

    satellite_data = df[df["Satellite"] == satellite_name]

    ax.plot(
        satellite_data["X_km"],
        satellite_data["Y_km"],
        satellite_data["Z_km"],
        label=satellite_name,
        linewidth=2
    )

    # Mark the first predicted position
    ax.scatter(
        satellite_data["X_km"].iloc[0],
        satellite_data["Y_km"].iloc[0],
        satellite_data["Z_km"].iloc[0],
        s=35
    )

# STEP 5: LABEL THE GRAPH

ax.set_title("ORBITGUARD - 3D Satellite Orbital Visualization")
ax.set_xlabel("X Position (km)")
ax.set_ylabel("Y Position (km)")
ax.set_zlabel("Z Position (km)")

ax.legend()

ax.set_box_aspect([1, 1, 1])

plt.tight_layout()

plt.savefig("orbit_visualization.png", dpi=300)

plt.show()