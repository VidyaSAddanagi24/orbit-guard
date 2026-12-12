import subprocess
import sys
import time
from datetime import datetime

REFRESH_SECONDS = 10

print("====================================")
print(" ORBITGUARD - CONTINUOUS SIMULATION")
print("====================================")
print("Refresh interval:", REFRESH_SECONDS, "seconds")
print("Press Ctrl + C to stop.\n")

try:
    while True:

        print("\n------------------------------------")
        print("Update time:", datetime.now())
        print("------------------------------------")

        # 1. Generate fresh orbital predictions
        print("\nSTEP 1: Updating orbital predictions")

        result = subprocess.run(
            [sys.executable, "orbital_data.py"]
        )

        if result.returncode != 0:
            print("Orbital prediction failed. Skipping this cycle.")
            time.sleep(REFRESH_SECONDS)
            continue

        # 2. Generate simulated sensor measurements
        print("\nSTEP 2: Generating sensor measurements")

        result = subprocess.run(
            [sys.executable, "sensor_simulation.py"]
        )

        if result.returncode != 0:
            print("Sensor simulation failed.")
            time.sleep(REFRESH_SECONDS)
            continue

        print("\nORBITGUARD DATA UPDATED SUCCESSFULLY!")
        print("Next update in", REFRESH_SECONDS, "seconds.")

        time.sleep(REFRESH_SECONDS)

except KeyboardInterrupt:
    print("\nContinuous simulation stopped.")
