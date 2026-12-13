
from dataclasses import dataclass
import numpy as np


@dataclass
class SpaceObject:
    object_id: str
    name: str
    object_type: str
    altitude_km: float
    inclination_deg: float
    raan_deg: float
    phase_deg: float
    priority: str = "MEDIUM"

    def state_at(self, elapsed_seconds):
        from orbitguard.orbital import propagate_circular_orbit

        return propagate_circular_orbit(
            self.altitude_km,
            self.inclination_deg,
            self.raan_deg,
            self.phase_deg,
            elapsed_seconds
        )


def create_default_objects():
    return [
        SpaceObject(
            "SYN-001", "SAT-ALPHA", "Satellite",
            550, 51.6, 10, 0, "HIGH"
        ),
        SpaceObject(
            "SYN-002", "SAT-BRAVO", "Satellite",
            700, 97, 55, 80, "MEDIUM"
        ),
        SpaceObject(
            "SYN-003", "SAT-CHARLIE", "Satellite",
            850, 70, 120, 160, "LOW"
        ),
        SpaceObject(
            "SYN-004", "DEBRIS-01", "Debris",
            600, 52, 15, 210, "HIGH"
        ),
        SpaceObject(
            "SYN-005", "DEBRIS-02", "Debris",
            950, 98, 210, 280, "LOW"
        ),
    ]
