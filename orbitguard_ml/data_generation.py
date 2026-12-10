"""Synthetic orbital tracking data generator.
All data here is SIMULATED, not real satellite observations."""

import numpy as np
import pandas as pd

NORMAL_STEP_SECONDS = 60.0
ANOMALY_TYPES = ["residual_growth", "sudden_deviation", "observation_gap"]


def make_scenario(scenario_id, scenario_type, rng, n_steps=200):
    """Simulate one tracked object over n_steps observations."""
    # 1. Normal behaviour (units: km, km/s, seconds)
    position_residual = np.abs(rng.normal(0.10, 0.03, n_steps))
    velocity_residual = np.abs(rng.normal(0.0001, 0.00003, n_steps))
    position_uncertainty = np.abs(rng.normal(0.20, 0.02, n_steps))
    orbital_deviation = np.abs(rng.normal(0.50, 0.15, n_steps))
    time_since_last_obs = rng.normal(NORMAL_STEP_SECONDS, 3.0, n_steps)
    is_anomaly = np.zeros(n_steps, dtype=int)

    # 2. Inject an anomaly starting at a random step
    if scenario_type != "normal":
        start = int(rng.integers(80, 140))

        if scenario_type == "residual_growth":
            steps_after = np.arange(n_steps - start)
            growth = rng.uniform(0.03, 0.08)  # km per step
            position_residual[start:] += growth * steps_after
            velocity_residual[start:] += growth * 0.001 * steps_after
            position_uncertainty[start:] += growth * 0.5 * steps_after
            is_anomaly[start:] = 1

        elif scenario_type == "sudden_deviation":
            end = start + 30
            position_residual[start:end] += rng.uniform(3.0, 8.0)
            velocity_residual[start:end] += rng.uniform(0.002, 0.008)
            orbital_deviation[start:end] += rng.uniform(5.0, 15.0)
            is_anomaly[start:end] = 1

        elif scenario_type == "observation_gap":
            end = start + 10
            gap = rng.uniform(600.0, 1800.0, end - start)
            time_since_last_obs[start:end] = gap
            position_uncertainty[start:end] += 0.002 * gap
            is_anomaly[start:end] = 1

    # 3. Residual growth = change in residual over the last 5 observations
    residual_growth = (
        pd.Series(position_residual).diff(5).fillna(0.0).to_numpy()
    )

    return pd.DataFrame({
        "scenario_id": scenario_id,
        "elapsed_time_s": np.cumsum(time_since_last_obs),
        "position_residual_km": position_residual,
        "velocity_residual_kms": velocity_residual,
        "position_uncertainty_km": position_uncertainty,
        "residual_growth_5step_km": residual_growth,
        "time_since_last_obs_s": time_since_last_obs,
        "orbital_deviation_km": orbital_deviation,
        # Labels below are GROUND TRUTH: for scoring only, never model input
        "scenario_type": scenario_type,
        "is_anomaly": is_anomaly,
        "data_source": "SIMULATED",
    })


def make_dataset(n_normal, n_anomalous, seed, prefix):
    """Build many scenarios using one fixed random seed."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_normal):
        frames.append(make_scenario(f"{prefix}_N{i:03d}", "normal", rng))
    for i in range(n_anomalous):
        kind = ANOMALY_TYPES[i % len(ANOMALY_TYPES)]
        frames.append(make_scenario(f"{prefix}_A{i:03d}", kind, rng))
    return pd.concat(frames, ignore_index=True)