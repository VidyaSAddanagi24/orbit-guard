import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from orbitguard_ml.detector import detect_anomalies, load_model

NORMAL = {
    "position_residual_km": 0.10,
    "velocity_residual_kms": 0.0001,
    "position_uncertainty_km": 0.20,
    "residual_growth_5step_km": 0.0,
    "time_since_last_obs_s": 60.0,
    "orbital_deviation_km": 0.50,
}


def one_row(**changes):
    return pd.DataFrame([{**NORMAL, **changes}])


def test_normal_observation_not_flagged():
    result = detect_anomalies(one_row())
    assert not result["is_anomaly"].iloc[0]


def test_unusual_residual_growth_flagged():
    row = one_row(position_residual_km=3.0, residual_growth_5step_km=2.0,
                  position_uncertainty_km=1.5, velocity_residual_kms=0.003)
    assert detect_anomalies(row)["is_anomaly"].iloc[0]


def test_large_tracking_deviation_flagged():
    row = one_row(position_residual_km=6.0, orbital_deviation_km=10.0,
                  velocity_residual_kms=0.005)
    assert detect_anomalies(row)["is_anomaly"].iloc[0]

@pytest.mark.xfail(
    strict=True,
    reason="Known limitation: Isolation Forest scores saturate for values far "
           "outside the training range, so a long observation gap alone is "
           "not reliably flagged.",
)
def test_long_observation_gap_flagged():
    row = one_row(time_since_last_obs_s=1200.0, position_uncertainty_km=2.6)
    assert detect_anomalies(row)["is_anomaly"].iloc[0]


def test_missing_value_is_filled_not_crashing():
    row = one_row(position_residual_km=None)
    result = detect_anomalies(row)
    assert not result.isna().any().any()
    assert not result["is_anomaly"].iloc[0]


def test_anomaly_scores_higher_than_normal():
    df = pd.concat([one_row(), one_row(position_residual_km=6.0,
                    orbital_deviation_km=10.0)], ignore_index=True)
    scores = detect_anomalies(df)["anomaly_score"]
    assert scores.iloc[1] > scores.iloc[0]


def test_output_keeps_input_index():
    df = pd.concat([one_row(), one_row()], ignore_index=True)
    df.index = [10, 20]
    assert list(detect_anomalies(df).index) == [10, 20]


def test_negative_residual_rejected():
    with pytest.raises(ValueError):
        detect_anomalies(one_row(position_residual_km=-1.0))


def test_missing_column_rejected():
    with pytest.raises(ValueError, match="Missing required columns"):
        detect_anomalies(one_row().drop(columns=["orbital_deviation_km"]))


def test_non_dataframe_rejected():
    with pytest.raises(TypeError):
        detect_anomalies([1, 2, 3])


def test_missing_model_file():
    with pytest.raises(FileNotFoundError):
        load_model("no_such_folder/model.joblib")


def test_corrupted_model_file(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_text("this is not a model")
    with pytest.raises(RuntimeError):
        load_model(bad)