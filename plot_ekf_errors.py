import pandas as pd
import matplotlib.pyplot as plt

# Load EKF validation results
df = pd.read_csv("ekf_validation_results.csv")

# Position error plot
plt.figure(figsize=(10, 5))
plt.plot(
    range(1, len(df) + 1),
    df["Position_Error_km"],
    marker="o"
)
plt.xlabel("EKF Update Number")
plt.ylabel("Position Error (km)")
plt.title("ORBITGUARD - Position Estimation Error")
plt.grid(True)
plt.tight_layout()
plt.savefig("position_error_plot.png")
plt.show()

# Velocity error plot
plt.figure(figsize=(10, 5))
plt.plot(
    range(1, len(df) + 1),
    df["Velocity_Error_km_s"],
    marker="o"
)
plt.xlabel("EKF Update Number")
plt.ylabel("Velocity Error (km/s)")
plt.title("ORBITGUARD - Velocity Estimation Error")
plt.grid(True)
plt.tight_layout()
plt.savefig("velocity_error_plot.png")
plt.show()

print("Both error plots saved successfully.")
