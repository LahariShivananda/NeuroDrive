from math import sqrt
from typing import Optional

from backend.models.vehicle import VehicleState


def calculate_time_to_collision(
    ego_state: VehicleState,
    vehicle_state: VehicleState,
) -> Optional[float]:
    """
    Calculate time to collision between the ego vehicle
    and another vehicle.

    The calculation uses relative position and relative
    velocity in the ego-local coordinate system.

    Returns:
        Time to collision in seconds if the vehicles are
        moving directly toward the same point.

        None if:
        - position is unavailable
        - velocity is unavailable
        - the vehicles are not approaching
        - their relative paths do not intersect
    """

    if ego_state.position is None or vehicle_state.position is None:
        return None

    if ego_state.velocity is None or vehicle_state.velocity is None:
        return None

    relative_position = (
        vehicle_state.position[0] - ego_state.position[0],
        vehicle_state.position[1] - ego_state.position[1],
    )

    relative_velocity = (
        vehicle_state.velocity[0] - ego_state.velocity[0],
        vehicle_state.velocity[1] - ego_state.velocity[1],
    )

    distance_squared = (
        relative_position[0] ** 2
        + relative_position[1] ** 2
    )

    if distance_squared == 0:
        return 0.0

    relative_speed_squared = (
        relative_velocity[0] ** 2
        + relative_velocity[1] ** 2
    )

    if relative_speed_squared == 0:
        return None

    distance = sqrt(distance_squared)

    closing_rate = -(
        relative_position[0] * relative_velocity[0]
        + relative_position[1] * relative_velocity[1]
    ) / distance

    if closing_rate <= 0:
        return None

    closest_time = -(
        relative_position[0] * relative_velocity[0]
        + relative_position[1] * relative_velocity[1]
    ) / relative_speed_squared

    if closest_time <= 0:
        return None

    closest_x = (
        relative_position[0]
        + relative_velocity[0] * closest_time
    )

    closest_y = (
        relative_position[1]
        + relative_velocity[1] * closest_time
    )

    closest_distance = sqrt(
        closest_x ** 2 + closest_y ** 2
    )

    if closest_distance > 1e-6:
        return None

    return round(closest_time, 3)


def calculate_ttc(
    ego_state: VehicleState,
    vehicle_state: VehicleState,
) -> Optional[float]:
    """
    Short alias for calculate_time_to_collision().
    """

    return calculate_time_to_collision(
        ego_state,
        vehicle_state,
    )