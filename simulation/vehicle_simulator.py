from dataclasses import dataclass
from typing import Tuple
from datetime import datetime
import math
from backend.models.vehicle import VehicleState

from backend.models.messages import VehicleMessage

@dataclass
class SimulatedVehicle:
    """
    Represents a simulated surrounding vehicle.

    Position is relative to the ego vehicle.
    Velocity is expressed in the ego-local coordinate frame.
    """

    vehicle_id: str
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    acceleration: float = 0.0
    heading: float = 0.0
    confidence: float = 1.0

    MS_TO_KMH = 3.6

    def to_vehicle_state(self) -> VehicleState:
        """
        Convert the simulated vehicle into a VehicleState.
        """

        return VehicleState(
            vehicle_id=self.vehicle_id,
            position=self.position,
            speed=self._calculate_speed(
                self.velocity
            ),
            velocity=self.velocity,
            acceleration=self.acceleration,
            heading=self.heading,
            confidence=self.confidence
        )

    def to_vehicle_message(
        self,
        ego_heading: float = 0.0,
        timestamp: datetime | None = None
    ) -> VehicleMessage:
        """
        Convert the simulated vehicle into a
        hardware-independent V2V message.

        Position is converted from ego-local Cartesian
        coordinates into range and relative angle.

        Velocity is converted from the ego-local frame
        into an absolute vehicle heading.
        """

        x, y = self.position

        range_value = (
            x ** 2 +
            y ** 2
        ) ** 0.5

        angle = math.degrees(
            math.atan2(y, x)
        )

        vx, vy = self.velocity

        speed_ms = (
            vx ** 2 +
            vy ** 2
        ) ** 0.5

        speed_kmh = (
            speed_ms *
            self.MS_TO_KMH
        )

        if speed_ms == 0:
            heading = self.heading

        else:
            local_heading = math.degrees(
                math.atan2(vy, vx)
            )

            heading = (
                local_heading +
                ego_heading
            ) % 360

        return VehicleMessage(
            vehicle_id=self.vehicle_id,
            timestamp=(
                timestamp
                if timestamp is not None
                else datetime.now()
            ),
            speed=round(speed_kmh, 3),
            acceleration=self.acceleration,
            range=round(range_value, 3),
            angle=round(angle, 3),
            heading=round(heading, 3),
            data_quality=self.confidence
        )

    def _calculate_speed(
        self,
        velocity: Tuple[float, float]
    ) -> float:
        """
        Calculate speed in km/h from velocity in m/s.
        """

        vx, vy = velocity

        speed_ms = (
            vx ** 2 +
            vy ** 2
        ) ** 0.5

        return round(
            speed_ms * self.MS_TO_KMH,
            3
        )


class VehicleSimulator:
    """
    Simple deterministic simulator for surrounding vehicles.

    The simulator uses a constant-acceleration model to update
    the position and velocity of a simulated vehicle.
    """

    def __init__(
        self,
        vehicle: SimulatedVehicle
    ):
        self.vehicle = vehicle

    def step(
        self,
        time_ahead: float
    ) -> VehicleState:
        """
        Advance the simulated vehicle by the given time.

        Position:

            p = p0 + v0*t + 0.5*a*t²

        Velocity:

            v = v0 + a*t

        Acceleration is applied along the current
        direction of travel.

        For braking, the vehicle is prevented from
        reversing after its speed reaches zero.
        """

        if time_ahead < 0:
            raise ValueError(
                "time_ahead cannot be negative"
            )

        x, y = self.vehicle.position
        vx, vy = self.vehicle.velocity

        acceleration = self.vehicle.acceleration

        speed = (
            vx ** 2 +
            vy ** 2
        ) ** 0.5

        if speed == 0:
            ax = 0.0
            ay = 0.0

        else:
            ax = acceleration * vx / speed
            ay = acceleration * vy / speed

        # If the vehicle is braking strongly enough to reach
        # zero speed before the requested time, calculate only
        # until the stopping point.
        if acceleration < 0:

            stopping_time = (
                speed /
                abs(acceleration)
            )

            if time_ahead >= stopping_time:

                distance_until_stop = (
                    speed *
                    stopping_time
                    +
                    0.5 *
                    acceleration *
                    stopping_time ** 2
                )

                direction_x = (
                    vx /
                    speed
                )

                direction_y = (
                    vy /
                    speed
                )

                new_x = (
                    x +
                    direction_x *
                    distance_until_stop
                )

                new_y = (
                    y +
                    direction_y *
                    distance_until_stop
                )

                new_velocity = (
                    0.0,
                    0.0
                )

                return VehicleState(
                    vehicle_id=self.vehicle.vehicle_id,
                    position=(
                        round(new_x, 3),
                        round(new_y, 3)
                    ),
                    speed=0.0,
                    velocity=new_velocity,
                    acceleration=acceleration,
                    heading=self.vehicle.heading,
                    confidence=self.vehicle.confidence
                )

        new_x = (
            x
            + vx * time_ahead
            + 0.5 * ax * time_ahead ** 2
        )

        new_y = (
            y
            + vy * time_ahead
            + 0.5 * ay * time_ahead ** 2
        )

        new_vx = vx + ax * time_ahead
        new_vy = vy + ay * time_ahead
    
        new_velocity = (
            round(new_vx, 3),
            round(new_vy, 3)
        )

        return VehicleState(
            vehicle_id=self.vehicle.vehicle_id,
            position=(
                round(new_x, 3),
                round(new_y, 3)
            ),
            speed=self.vehicle._calculate_speed(
                new_velocity
            ),
            velocity=new_velocity,
            acceleration=acceleration,
            heading=self.vehicle.heading,
            confidence=self.vehicle.confidence
        )