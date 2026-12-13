from dataclasses import dataclass
import math

APP_TITLE = "ORBITGUARD + ActiveSense"

# Earth gravitational parameter and mean radius.
MU_EARTH_KM3_S2 = 398600.4418
EARTH_RADIUS_KM = 6371.0

@dataclass(frozen=True)
class OrbitObjectConfig:
    object_id: str
    name: str
    object_type: str
    altitude_km: float
    inclination_deg: float
    raan_deg: float
    phase_deg: float
    color: str

# These are synthetic demonstration objects, not catalogued real satellites.
OBJECTS = [
    OrbitObjectConfig("SYN-001", "SAT-ALPHA", "Satellite", 550.0, 51.6, 10.0, 0.0, "#ff5a5f"),
    OrbitObjectConfig("SYN-002", "SAT-BRAVO", "Satellite", 700.0, 97.0, 55.0, 80.0, "#42a5f5"),
    OrbitObjectConfig("SYN-003", "SAT-CHARLIE", "Satellite", 850.0, 70.0, 120.0, 160.0, "#66bb6a"),
    OrbitObjectConfig("SYN-004", "DEBRIS-01", "Debris", 600.0, 52.0, 15.0, 210.0, "#ffca28"),
    OrbitObjectConfig("SYN-005", "DEBRIS-02", "Debris", 950.0, 98.0, 210.0, 280.0, "#ab7df6"),
]
