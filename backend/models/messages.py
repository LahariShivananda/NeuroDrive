from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class VehicleMessage:
    """
    Represents raw information received from a nearby vehicle.

    The message is intentionally hardware-independent.

    It does not require GPS coordinates and can work with
    partial information from different V2V technologies.
    """

    vehicle_id: str

    timestamp: datetime = field(default_factory=datetime.now)

    # --------------------------------------------------
    # Basic motion information
    # --------------------------------------------------

    speed: Optional[float] = None
    acceleration: Optional[float] = None

    # --------------------------------------------------
    # Relative measurements
    #
    # range = distance from ego vehicle
    # angle = bearing relative to ego vehicle
    # --------------------------------------------------

    range: Optional[float] = None
    angle: Optional[float] = None

    # --------------------------------------------------
    # Vehicle orientation
    #
    # 0°   = same reference direction
    # 90°  = perpendicular
    # 180° = opposite direction
    # --------------------------------------------------

    heading: Optional[float] = None

    # --------------------------------------------------
    # Communication information
    # --------------------------------------------------

    signal_strength: Optional[float] = None

    # 0.0 = unusable
    # 1.0 = highly reliable
    data_quality: float = 1.0

    # --------------------------------------------------
    # Availability helpers
    # --------------------------------------------------

    def has_range(self) -> bool:
        return self.range is not None

    def has_angle(self) -> bool:
        return self.angle is not None

    def has_speed(self) -> bool:
        return self.speed is not None

    def has_acceleration(self) -> bool:
        return self.acceleration is not None

    def has_heading(self) -> bool:
        return self.heading is not None

    # --------------------------------------------------
    # Heading normalization
    # --------------------------------------------------

    def normalized_heading(self) -> Optional[float]:
        """
        Return heading normalized to [0, 360).

        Example:

            -10°  -> 350°
            370°  -> 10°
        """

        if self.heading is None:
            return None

        return self.heading % 360

    # --------------------------------------------------
    # Basic validation
    # --------------------------------------------------

    def is_valid(self) -> bool:
        """
        Validate the message before it enters the
        NeuroDrive processing pipeline.
        """

        # Vehicle ID is mandatory.
        if not self.vehicle_id:
            return False

        # Speed cannot be negative.
        if self.speed is not None and self.speed < 0:
            return False

        # Acceleration must be physically reasonable.
        if (
            self.acceleration is not None
            and abs(self.acceleration) > 30
        ):
            return False

        # Range cannot be negative.
        if self.range is not None and self.range < 0:
            return False

        # Relative angle should normally be [-180, 180].
        if (
            self.angle is not None
            and not -180 <= self.angle <= 180
        ):
            return False

        # Heading should normally be [0, 360].
        if (
            self.heading is not None
            and not 0 <= self.heading < 360
        ):
            return False

        # Signal strength is typically represented
        # as a negative dBm value.
        if (
            self.signal_strength is not None
            and self.signal_strength > 0
        ):
            return False

        # Data quality must be between 0 and 1.
        if not 0 <= self.data_quality <= 1:
            return False

        return True