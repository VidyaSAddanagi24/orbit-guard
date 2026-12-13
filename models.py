from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class OrbitalState:
    object_id: str
    name: str
    timestamp_elapsed_s: float
    position_km: Tuple[float, float, float]
    velocity_km_s: Tuple[float, float, float]
