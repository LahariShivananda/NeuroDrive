from dataclasses import dataclass
from math import sqrt
from typing import Optional, Tuple

from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState


@dataclass
class RelativeMotion:
    """
    Describes the motion of another vehicle relative
    to the ego vehicle.

    Coordinate convention:

        +X = ego forward
        +Y = ego left

    VehicleState.position and VehicleState.velocity
    are already expressed in this ego-local frame.
    """

    relative_position: Optional[Tuple[float, float]]

    relative_velocity: Optional[Tuple[float, float]]

    relative_speed: Optional[float]

    closing_speed: Optional[float]


def calculate_relative_motion(
    ego: EgoVehicleState,
    vehicle: VehicleState
) -> RelativeMotion:

    if vehicle.position is None:
        return RelativeMotion(
            relative_position=None,
            relative_velocity=None,
            relative_speed=None,
            closing_speed=None
        )

    if vehicle.velocity is None:
        return RelativeMotion(
            relative_position=vehicle.position,
            relative_velocity=None,
            relative_speed=None,
            closing_speed=None
        )

    # Vehicle position is already relative to ego.
    relative_position = (
        vehicle.position[0],
        vehicle.position[1]
    )

    # Both velocities are expressed in the ego-local frame.
    relative_velocity = (
        vehicle.velocity[0] - ego.velocity[0],
        vehicle.velocity[1] - ego.velocity[1]
    )

    relative_speed = sqrt(
        relative_velocity[0] ** 2 +
        relative_velocity[1] ** 2
    )

    distance = sqrt(
        relative_position[0] ** 2 +
        relative_position[1] ** 2
    )

    if distance == 0:
        closing_speed = 0.0

    else:
        closing_speed = -(
            (
                relative_position[0] *
                relative_velocity[0]
            ) +
            (
                relative_position[1] *
                relative_velocity[1]
            )
        ) / distance

    return RelativeMotion(
        relative_position=(
            round(relative_position[0], 3),
            round(relative_position[1], 3)
        ),

        relative_velocity=(
            round(relative_velocity[0], 3),
            round(relative_velocity[1], 3)
        ),

        relative_speed=round(
            relative_speed,
            3
        ),

        closing_speed=round(
            closing_speed,
            3
        )
    )