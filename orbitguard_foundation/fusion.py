
import numpy as np


def fuse_measurements(measurements):

    station = np.asarray(
        measurements["station_position_km"],
        dtype=float
    )

    lidar = measurements["lidar"]
    radar = measurements["radar"]
    optical = measurements["optical"]

    lidar_range = float(lidar["range_km"])
    radar_range = float(radar["range_km"])

    lidar_sigma = float(lidar["sigma_km"])
    radar_sigma = float(radar["sigma_range_km"])

    lidar_weight = 1.0 / max(lidar_sigma**2, 1e-12)
    radar_weight = 1.0 / max(radar_sigma**2, 1e-12)

    fused_range = (
        lidar_weight * lidar_range +
        radar_weight * radar_range
    ) / (lidar_weight + radar_weight)

    range_sigma = np.sqrt(
        1.0 / (lidar_weight + radar_weight)
    )

    azimuth = float(optical["azimuth_rad"])
    elevation = float(optical["elevation_rad"])

    direction = np.array([
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation)
    ])

    position = station + fused_range * direction

    angle_sigma = float(optical["sigma_angle_rad"])

    cross_track_sigma = fused_range * angle_sigma

    total_uncertainty = np.sqrt(
        range_sigma**2 + cross_track_sigma**2
    )

    return {
        "position_km": position,
        "position_sigma_km": np.array([
            total_uncertainty,
            total_uncertainty,
            total_uncertainty
        ]),
        "total_position_uncertainty_km": total_uncertainty,
        "radar_lidar_difference_km": abs(
            radar_range - lidar_range
        ),
        "fused_range_km": fused_range
    }
