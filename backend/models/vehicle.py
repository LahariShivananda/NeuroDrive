from dataclasses import dataclass, field
from typing import Optional, Tuple
from datetime import datetime


@dataclass
class VehicleState:
    """
    Represents the current estimated state of a vehicle.

    All position and motion values are relative to the ego vehicle's
    local coordinate system unless otherwise specified.
    """

    vehicle_id: str

    # Position relative to ego vehicle: (x, y) in meters
    # x = forward/backward
    # y = left/right
    position: Optional[Tuple[float, float]] = None

    # Velocity
    speed: Optional[float] = None
    velocity: Optional[Tuple[float, float]] = None

    # Acceleration
    acceleration: Optional[float] = None

    # Heading in degrees, if available
    heading: Optional[float] = None

    # Time at which this state was recorded
    timestamp: datetime = field(default_factory=datetime.now)

    # How reliable our current estimate is
    confidence: float = 1.0

    def is_position_available(self) -> bool:
        return self.position is not None

    def is_heading_available(self) -> bool:
        return self.heading is not None

    def is_speed_available(self) -> bool:
        return self.speed is not None