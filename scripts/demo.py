import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from orbitguard_ml.data_generation import make_scenario
from orbitguard_ml.detector import detect_anomalies

rng = np.random.default_rng(2024)
scenarios = {
    "Normal tracking": make_scenario("DEMO_N", "normal", rng),
    "Anomalous tracking (residual growth)": make_scenario("DEMO_A", "residual_growth", rng),
}

fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for col, (title, df) in enumerate(scenarios.items()):
    res = detect_anomalies(df)
    t = df["elapsed_time_s"] / 60
    flagged = res["is_anomaly"]
    print(f"{title}: {int(flagged.sum())} of {len(df)} observations flagged")

    top, bottom = axes[0, col], axes[1, col]
    top.plot(t, df["position_residual_km"], lw=1)
    top.scatter(t[flagged], df["position_residual_km"][flagged],
                color="red", s=12, label="flagged")
    top.set_title(title)
    top.set_ylabel("Position residual (km)")
    top.legend()

    bottom.plot(t, res["anomaly_score"], lw=1, color="gray")
    bottom.axhline(0, color="red", ls="--", lw=1)
    bottom.set_ylabel("Anomaly score")
    bottom.set_xlabel("Elapsed time (min)")

fig.suptitle("ORBITGUARD anomaly detection demo (SIMULATED data)")
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent.parent / "examples" / "demo.png", dpi=120)
plt.show()