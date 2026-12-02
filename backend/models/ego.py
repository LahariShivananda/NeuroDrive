from dataclasses import dataclass
from typing import Tuple


@dataclass
class EgoVehicleState:
    """
    Represents the current state of the NeuroDrive vehicle.

    The ego vehicle is the reference point for all
    relative vehicle measurements.
    """

    position: Tuple[float, float] = (0.0, 0.0)

    # Velocity in metres/second
    velocity: Tuple[float, float] = (0.0, 0.0)

    # Speed in km/h
    speed: float = 0.0

    # Heading in degrees
    heading: float = 0.0

    # Acceleration in m/s²
    acceleration: float = 0.0