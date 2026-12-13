import math
import numpy as np

from orbitguard.config import EARTH_RADIUS_KM, MU_EARTH_KM3_S2

def rotation_matrix_3d(raan_rad: float, inclination_rad: float) -> np.ndarray:
    """Rotate an orbital-plane vector into an Earth-centred inertial-style frame."""
    cos_o, sin_o = math.cos(raan_rad), math.sin(raan_rad)
    cos_i, sin_i = math.cos(inclination_rad), math.sin(inclination_rad)

    # R3(RAAN) * R1(inclination)
    return np.array([
        [cos_o, -sin_o * cos_i, sin_o * sin_i],
        [sin_o,  cos_o * cos_i, -cos_o * sin_i],
        [0.0,    sin_i,          cos_i],
    ], dtype=float)

def state_for_object(obj, elapsed_seconds: float) -> dict:
    """
    Calculate position and velocity for a circular two-body orbit.

    This is an idealized foundation model. It omits eccentricity,
    perturbations, drag, third-body effects and Earth rotation.
    """
    radius_km = EARTH_RADIUS_KM + obj.altitude_km
    mean_motion = math.sqrt(MU_EARTH_KM3_S2 / radius_km**3)
    phase_0 = math.radians(obj.phase_deg)
    phase = phase_0 + mean_motion * elapsed_seconds

    position_orbit = np.array([
        radius_km * math.cos(phase),
        radius_km * math.sin(phase),
        0.0,
    ])

    velocity_orbit = np.array([
        -radius_km * mean_motion * math.sin(phase),
        radius_km * mean_motion * math.cos(phase),
        0.0,
    ])

    rotation = rotation_matrix_3d(
        math.radians(obj.raan_deg),
        math.radians(obj.inclination_deg),
    )

    position = rotation @ position_orbit
    velocity = rotation @ velocity_orbit

    period_seconds = 2.0 * math.pi / mean_motion
    speed = float(np.linalg.norm(velocity))

    return {
        "object_id": obj.object_id,
        "name": obj.name,
        "object_type": obj.object_type,
        "altitude_km": obj.altitude_km,
        "period_min": period_seconds / 60.0,
        "position_km": position,
        "velocity_km_s": velocity,
        "speed_km_s": speed,
    }

def orbit_path_for_object(obj, samples: int = 240) -> np.ndarray:
    """Return one idealized orbital path for display, as XYZ rows in km."""
    radius_km = EARTH_RADIUS_KM + obj.altitude_km
    angles = np.linspace(0.0, 2.0 * math.pi, samples)
    orbit_points = np.column_stack([
        radius_km * np.cos(angles),
        radius_km * np.sin(angles),
        np.zeros_like(angles),
    ])
    rotation = rotation_matrix_3d(
        math.radians(obj.raan_deg),
        math.radians(obj.inclination_deg),
    )
    return (rotation @ orbit_points.T).T
