import subprocess
import sys

steps = [
    ("Updating satellite TLE data", "update_tle.py"),
    ("Generating orbital predictions", "orbital_data.py"),
    ("Opening 3D orbital visualization", "orbit_visualization.py")
]

for description, filename in steps:
    print(f"\n{'=' * 50}")
    print(description)
    print("=" * 50)

    result = subprocess.run([sys.executable, filename])

    if result.returncode != 0:
        print(f"\nERROR: {filename} failed.")
        sys.exit(result.returncode)

print("\nORBITGUARD UPDATE COMPLETED SUCCESSFULLY!")
