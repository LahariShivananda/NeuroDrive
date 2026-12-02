from typing import Optional
import math

from backend.models.messages import VehicleMessage
from backend.models.vehicle import VehicleState


class VehicleTracker:
    """
    Converts incoming VehicleMessage objects into estimated
    VehicleState objects.

    Internal physics convention:

        position   -> metres
        velocity   -> metres/second
        speed      -> km/h
        acceleration -> m/s²
        heading    -> degrees
    """

    KMH_TO_MS = 1000.0 / 3600.0

    def __init__(self):
        self.states = {}

    def process_message(
        self,
        message: VehicleMessage,
        ego_heading: float = 0.0
    ) -> Optional[VehicleState]:
        """
        Process a single incoming vehicle message.

        Returns:
            VehicleState if the message is valid,
            otherwise None.
        """

        if not message.is_valid():
            return None

        vehicle_id = message.vehicle_id

        position = self._estimate_position(
            message.range,
            message.angle
        )

        velocity = self._estimate_velocity(
            message.speed,
            message.heading,
            ego_heading
        )

        acceleration = self._normalize_acceleration(
            message.acceleration
        )

        state = VehicleState(
            vehicle_id=vehicle_id,
            position=position,
            speed=message.speed,
            velocity=velocity,
            acceleration=acceleration,
            heading=message.heading,
            timestamp=message.timestamp,
            confidence=self._calculate_confidence(message)
        )

        self.states[vehicle_id] = state

        return state

    def get_state(
        self,
        vehicle_id: str
    ) -> Optional[VehicleState]:

        return self.states.get(vehicle_id)

    # --------------------------------------------------
    # Position
    # --------------------------------------------------

    def _estimate_position(
        self,
        range_value: Optional[float],
        angle: Optional[float]
    ):

        if range_value is None or angle is None:
            return None

        angle_rad = math.radians(angle)

        x = range_value * math.cos(angle_rad)
        y = range_value * math.sin(angle_rad)

        return (
            round(x, 3),
            round(y, 3)
        )

    # --------------------------------------------------
    # Velocity
    # --------------------------------------------------

    def _estimate_velocity(
        self,
        speed: Optional[float],
        vehicle_heading: Optional[float],
        ego_heading: float = 0.0
    ):
        """
        Estimate vehicle velocity in the ego-local coordinate frame.

        ego-local convention:

          +X = ego forward
          +Y = ego left

        vehicle_heading and ego_heading are absolute headings
        expressed in degrees.
        """

        if speed is None or vehicle_heading is None:
            return None

        speed_ms = (
            speed * self.KMH_TO_MS
        )

        relative_heading = (
            vehicle_heading - ego_heading
        )

        heading_rad = math.radians(
            relative_heading
        )

        vx = speed_ms * math.cos(
            heading_rad
        )

        vy = speed_ms * math.sin(
            heading_rad
        )

        return (
            round(vx, 3),
            round(vy, 3)
        )

    # --------------------------------------------------
    # Acceleration
    # --------------------------------------------------

    def _normalize_acceleration(
        self,
        acceleration: Optional[float]
    ) -> Optional[float]:

        if acceleration is None:
            return None

        return round(
            acceleration,
            3
        )

    # --------------------------------------------------
    # Confidence
    # --------------------------------------------------

    def _calculate_confidence(
        self,
        message: VehicleMessage
    ) -> float:

        fields = [
            message.speed,
            message.range,
            message.angle,
            message.heading,
            message.acceleration
        ]

        available_fields = sum(
            field is not None
            for field in fields
        )

        confidence = (
            available_fields / len(fields)
        )

        confidence *= message.data_quality

        return round(
            confidence,
            3
        )