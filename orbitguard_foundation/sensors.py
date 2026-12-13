
import numpy as np

from orbitguard.config import (
    EARTH_RADIUS_KM,
    SENSOR_STATION_ALTITUDE_KM,
    LIDAR_RANGE_NOISE_KM,
    RADAR_RANGE_NOISE_KM,
    OPTICAL_ANGLE_NOISE_DEG
)


def generate_measurements(
    true_position_km,
    true_velocity_km_s,
    rng=None
):
    if rng is None:
        rng = np.random.default_rng()

    station = np.array([
        EARTH_RADIUS_KM + SENSOR_STATION_ALTITUDE_KM,
        0.0,
        0.0
    ])

    relative_position = np.asarray(true_position_km) - station
    relative_velocity = np.asarray(true_velocity_km_s)

    true_range = np.linalg.norm(relative_position)

    if true_range < 1e-9:
        raise ValueError("Object is too close to the sensor station.")

    direction = relative_position / true_range

    true_range_rate = np.dot(direction, relative_velocity)

    azimuth = np.arctan2(
        relative_position[1],
        relative_position[0]
    )

    elevation = np.arctan2(
        relative_position[2],
        np.hypot(
            relative_position[0],
            relative_position[1]
        )
    )

    angle_sigma = np.radians(OPTICAL_ANGLE_NOISE_DEG)

    return {
        "station_position_km": station,

        "lidar": {
            "range_km": true_range + rng.normal(
                0, LIDAR_RANGE_NOISE_KM
            ),
            "sigma_km": LIDAR_RANGE_NOISE_KM
        },

        "radar": {
            "range_km": true_range + rng.normal(
                0, RADAR_RANGE_NOISE_KM
            ),
            "range_rate_km_s": true_range_rate + rng.normal(
                0, 0.0005
            ),
            "sigma_range_km": RADAR_RANGE_NOISE_KM,
            "sigma_range_rate_km_s": 0.0005
        },

        "optical": {
            "azimuth_rad": azimuth + rng.normal(
                0, angle_sigma
            ),
            "elevation_rad": elevation + rng.normal(
                0, angle_sigma
            ),
            "sigma_angle_rad": angle_sigma
        }
    }
