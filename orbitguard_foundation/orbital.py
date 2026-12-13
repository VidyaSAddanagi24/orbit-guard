
import numpy as np
from orbitguard.config import EARTH_RADIUS_KM, EARTH_MU_KM3_S2


def rotation_matrix(raan, inclination):
    cos_o = np.cos(raan)
    sin_o = np.sin(raan)
    cos_i = np.cos(inclination)
    sin_i = np.sin(inclination)

    return np.array([
        [cos_o, -sin_o * cos_i, sin_o * sin_i],
        [sin_o, cos_o * cos_i, -cos_o * sin_i],
        [0.0, sin_i, cos_i]
    ])


def propagate_circular_orbit(
    altitude_km,
    inclination_deg,
    raan_deg,
    phase_deg,
    elapsed_seconds
):
    radius = EARTH_RADIUS_KM + altitude_km

    inclination = np.radians(inclination_deg)
    raan = np.radians(raan_deg)
    phase = np.radians(phase_deg)

    mean_motion = np.sqrt(EARTH_MU_KM3_S2 / radius**3)
    angle = phase + mean_motion * elapsed_seconds

    position_orbital = np.array([
        radius * np.cos(angle),
        radius * np.sin(angle),
        0.0
    ])

    speed = np.sqrt(EARTH_MU_KM3_S2 / radius)

    velocity_orbital = np.array([
        -speed * np.sin(angle),
        speed * np.cos(angle),
        0.0
    ])

    rotation = rotation_matrix(raan, inclination)

    position = rotation @ position_orbital
    velocity = rotation @ velocity_orbital

    return position, velocity
