from dataclasses import dataclass
from math import sqrt
from typing import List, Optional, Tuple

from backend.models.vehicle import VehicleState


@dataclass
class PredictedPosition:
    """
    Predicted position of a vehicle at a future time.
    """

    timestamp: float
    position: Tuple[float, float]


def predict_position(
    state: VehicleState,
    time_ahead: float
) -> Optional[Tuple[float, float]]:
    """
    Predict a vehicle's future position using a
    constant-velocity model.

    Formula:

        future_position = position + velocity * time
    """

    if state.position is None:
        return None

    if state.velocity is None:
        return None

    if time_ahead < 0:
        raise ValueError(
            "time_ahead cannot be negative"
        )

    x, y = state.position
    vx, vy = state.velocity

    future_x = x + (vx * time_ahead)
    future_y = y + (vy * time_ahead)

    return (
        round(future_x, 3),
        round(future_y, 3)
    )

def calculate_stopping_time(
    state: VehicleState
) -> Optional[float]:
    """
    Calculate the time required for a vehicle to
    reach zero speed under its current acceleration.

    The acceleration is assumed to act along the
    vehicle's current direction of travel.

    Returns:

        stopping time in seconds

    Returns None when:
        - velocity is unavailable
        - acceleration is unavailable
        - the vehicle is not braking

    A stationary vehicle has a stopping time of 0 seconds.
    """

    if state.velocity is None:
        return None

    if state.acceleration is None:
        return None

    speed = sqrt(
        state.velocity[0] ** 2 +
        state.velocity[1] ** 2
    )

    if speed == 0:
        return 0.0

    if state.acceleration >= 0:
        return None

    stopping_time = (
        speed /
        abs(state.acceleration)
    )

    return round(
        stopping_time,
        3
    )

def calculate_stopping_distance(
    state: VehicleState
) -> Optional[float]:
    """
    Calculate the distance required for a vehicle to
    reach zero speed under its current braking acceleration.

    The acceleration is assumed to act along the
    vehicle's current direction of travel.

    Formula:

        stopping_distance = v² / (2 × |a|)

    Returns:

        stopping distance in metres

    Returns None when:
        - velocity is unavailable
        - acceleration is unavailable
        - the vehicle is not braking

    A stationary vehicle has a stopping distance of 0 metres.
    """

    if state.velocity is None:
        return None

    if state.acceleration is None:
        return None

    speed = sqrt(
        state.velocity[0] ** 2 +
        state.velocity[1] ** 2
    )

    if speed == 0:
        return 0.0

    if state.acceleration >= 0:
        return None

    stopping_distance = (
        speed ** 2 /
        (
            2 *
            abs(state.acceleration)
        )
    )

    return round(
        stopping_distance,
        3
    )

def calculate_closest_approach(
    state: VehicleState,
    time_horizon: float = 5.0
) -> Optional[Tuple[float, float]]:
    """
    Calculate the exact closest approach of a vehicle
    to the origin using constant-velocity motion.

    The vehicle position is assumed to be expressed
    relative to the ego vehicle.

    Returns:

        (time_to_closest_approach, minimum_distance)

    The time is limited to the interval:

        0 <= t <= time_horizon

    Returns None when position or velocity is unavailable.
    """

    if state.position is None:
        return None

    if state.velocity is None:
        return None

    if time_horizon <= 0:
        raise ValueError(
            "time_horizon must be positive"
        )

    x, y = state.position
    vx, vy = state.velocity

    velocity_squared = (
        vx ** 2 +
        vy ** 2
    )

    # Stationary vehicle.
    if velocity_squared == 0:

        distance = sqrt(
            x ** 2 +
            y ** 2
        )

        return (
            0.0,
            round(distance, 3)
        )

    # Time at which distance from origin is minimized.
    time_at_closest_approach = -(
        (
            x * vx
        ) +
        (
            y * vy
        )
    ) / velocity_squared

    # The closest point must lie within the
    # prediction interval.
    time_at_closest_approach = max(
        0.0,
        min(
            time_at_closest_approach,
            time_horizon
        )
    )

    position = predict_position(
        state,
        time_at_closest_approach
    )

    if position is None:
        return None

    minimum_distance = sqrt(
        position[0] ** 2 +
        position[1] ** 2
    )

    return (
        round(time_at_closest_approach, 3),
        round(minimum_distance, 3)
    )

def calculate_closest_approach_with_acceleration(
    state: VehicleState,
    time_horizon: float = 5.0
) -> Optional[Tuple[float, float]]:
    """
    Calculate the closest approach of a vehicle to the
    origin using a constant-acceleration motion model.

    The vehicle position is assumed to be expressed
    relative to the ego vehicle.

    The scalar acceleration acts along the vehicle's
    current direction of travel.

    For braking, the vehicle stops when its speed
    reaches zero and remains stationary afterward.

    Returns:

        (time_to_closest_approach, minimum_distance)

    The time is limited to:

        0 <= t <= time_horizon

    Returns None when position or velocity is unavailable.
    """

    if state.position is None:
        return None

    if state.velocity is None:
        return None

    if time_horizon <= 0:
        raise ValueError(
            "time_horizon must be positive"
        )

    x, y = state.position
    vx, vy = state.velocity

    speed = sqrt(
        vx ** 2 +
        vy ** 2
    )

    # No acceleration means the existing constant-
    # velocity calculation is sufficient.
    if (
        state.acceleration is None
        or state.acceleration == 0
    ):
        return calculate_closest_approach(
            state,
            time_horizon=time_horizon
        )

    # A stationary vehicle remains stationary because
    # acceleration acts along its direction of travel.
    if speed == 0:

        distance = sqrt(
            x ** 2 +
            y ** 2
        )

        return (
            0.0,
            round(distance, 3)
        )

    acceleration = state.acceleration

    # Unit vector in the current direction of travel.
    direction_x = vx / speed
    direction_y = vy / speed

    # Split the initial position into:
    #
    # longitudinal component = position along travel direction
    # lateral component = position perpendicular to travel direction
    longitudinal_position = (
        x * direction_x +
        y * direction_y
    )

    lateral_x = (
        x -
        longitudinal_position * direction_x
    )

    lateral_y = (
        y -
        longitudinal_position * direction_y
    )

    lateral_distance_squared = (
        lateral_x ** 2 +
        lateral_y ** 2
    )

    # For the current straight-line model:
    #
    # s(t) = s0 + v0*t + 0.5*a*t²
    #
    # The vehicle remains physically valid only until
    # its speed reaches zero when braking.
    motion_horizon = time_horizon

    if acceleration < 0:

        stopping_time = (
            speed /
            abs(acceleration)
        )

        motion_horizon = min(
            time_horizon,
            stopping_time
        )

    candidates = [0.0, motion_horizon]

    # Find a time at which the longitudinal position
    # reaches zero. At that point, the vehicle is at its
    # minimum possible distance from the origin for
    # this straight-line motion.
    discriminant = (
        speed ** 2
        -
        2 *
        acceleration *
        longitudinal_position
    )

    if discriminant >= 0:

        sqrt_discriminant = sqrt(
            discriminant
        )

        if acceleration != 0:

            t1 = (
                -speed -
                sqrt_discriminant
            ) / (
                acceleration
            )

            t2 = (
                -speed +
                sqrt_discriminant
            ) / (
                acceleration
            )

            for candidate in (t1, t2):

                if (
                    0 <= candidate <= motion_horizon
                ):
                    candidates.append(
                        candidate
                    )

    best_time = 0.0
    best_distance = float("inf")

    for candidate in candidates:

        longitudinal = (
            longitudinal_position
            +
            speed * candidate
            +
            0.5 *
            acceleration *
            candidate ** 2
        )

        distance_squared = (
            lateral_distance_squared
            +
            longitudinal ** 2
        )

        distance = sqrt(
            distance_squared
        )

        if distance < best_distance:

            best_distance = distance
            best_time = candidate

    return (
        round(best_time, 3),
        round(best_distance, 3)
    )

def predict_position_with_acceleration(
    state: VehicleState,
    time_ahead: float
) -> Optional[Tuple[float, float]]:
    """
    Predict a vehicle's future position using a
    constant-acceleration model.

    The scalar acceleration is assumed to act along
    the vehicle's current direction of travel.

    For braking, the vehicle is prevented from reversing
    after its speed reaches zero.

    Formula:

        future_position =
            position
            + velocity * time
            + 0.5 * acceleration_vector * time²

    If acceleration is unavailable, the function
    falls back to constant-velocity prediction.
    """

    if state.position is None:
        return None

    if state.velocity is None:
        return None

    if time_ahead < 0:
        raise ValueError(
            "time_ahead cannot be negative"
        )

    if state.acceleration is None:
        return predict_position(
            state,
            time_ahead
        )

    x, y = state.position
    vx, vy = state.velocity

    velocity_magnitude = sqrt(
        vx ** 2 +
        vy ** 2
    )

    if velocity_magnitude == 0:
        return (
            round(x, 3),
            round(y, 3)
        )

    acceleration = state.acceleration

    # If the vehicle is braking strongly enough to reach
    # zero speed before the requested prediction time,
    # calculate only until the stopping point.
    if acceleration < 0:

        stopping_time = calculate_stopping_time(
            state
        )

        if stopping_time is not None and time_ahead >= stopping_time:

            distance_until_stop = calculate_stopping_distance(
                state
            )

            if distance_until_stop is None:
                return None
            direction_x = (
                vx /
                velocity_magnitude
            )

            direction_y = (
                vy /
                velocity_magnitude
            )

            stop_x = (
                x +
                direction_x *
                distance_until_stop
            )

            stop_y = (
                y +
                direction_y *
                distance_until_stop
            )

            return (
                round(stop_x, 3),
                round(stop_y, 3)
            )

    acceleration_x = (
        acceleration *
        vx /
        velocity_magnitude
    )

    acceleration_y = (
        acceleration *
        vy /
        velocity_magnitude
    )

    future_x = (
        x
        + (vx * time_ahead)
        + (
            0.5 *
            acceleration_x *
            time_ahead ** 2
        )
    )

    future_y = (
        y
        + (vy * time_ahead)
        + (
            0.5 *
            acceleration_y *
            time_ahead ** 2
        )
    )

    return (
        round(future_x, 3),
        round(future_y, 3)
    )


def predict_trajectory(
    state: VehicleState,
    time_horizon: float = 5.0,
    interval: float = 1.0
) -> List[PredictedPosition]:
    """
    Predict multiple future positions using a
    constant-velocity model.
    """

    if time_horizon <= 0:
        raise ValueError(
            "time_horizon must be positive"
        )

    if interval <= 0:
        raise ValueError(
            "interval must be positive"
        )

    predictions = []

    current_time = interval

    while current_time <= time_horizon:

        position = predict_position(
            state,
            current_time
        )

        if position is not None:

            predictions.append(
                PredictedPosition(
                    timestamp=current_time,
                    position=position
                )
            )

        current_time += interval

    return predictions


def predict_trajectory_with_acceleration(
    state: VehicleState,
    time_horizon: float = 5.0,
    interval: float = 1.0
) -> List[PredictedPosition]:
    """
    Predict multiple future positions using a
    constant-acceleration model.
    """

    if time_horizon <= 0:
        raise ValueError(
            "time_horizon must be positive"
        )

    if interval <= 0:
        raise ValueError(
            "interval must be positive"
        )

    predictions = []

    current_time = interval

    while current_time <= time_horizon:

        position = predict_position_with_acceleration(
            state,
            current_time
        )

        if position is not None:

            predictions.append(
                PredictedPosition(
                    timestamp=current_time,
                    position=position
                )
            )

        current_time += interval

    return predictions

def calculate_closest_approach_with_acceleration_vector(
    position: Tuple[float, float],
    velocity: Tuple[float, float],
    acceleration: Tuple[float, float],
    time_horizon: float = 5.0
) -> Tuple[float, float]:
    """
    Calculate the closest approach to the origin for
    two-dimensional constant-acceleration motion.

    Motion model:

        r(t) = r0 + v0*t + 0.5*a*t²

    The function respects the current vehicle model:
    if acceleration directly opposes the velocity and
    brings the vehicle to zero speed, the vehicle stops
    instead of reversing direction.

    Returns:

        (time_to_closest_approach, minimum_distance)

    The time is limited to:

        0 <= t <= time_horizon
    """

    if time_horizon <= 0:
        raise ValueError(
            "time_horizon must be positive"
        )

    x, y = position
    vx, vy = velocity
    ax, ay = acceleration

    # Zero acceleration reduces to constant velocity.
    if ax == 0 and ay == 0:

        state = VehicleState(
            vehicle_id="RELATIVE",
            position=position,
            velocity=velocity
        )

        return calculate_closest_approach(
            state,
            time_horizon=time_horizon
        )

    velocity_squared = (
        vx ** 2 +
        vy ** 2
    )

    speed = sqrt(
        velocity_squared
    )

    # A stationary relative state remains stationary
    # under this relative-motion calculation.
    if speed == 0:

        distance = sqrt(
            x ** 2 +
            y ** 2
        )

        return (
            0.0,
            round(distance, 3)
        )

    acceleration_squared = (
        ax ** 2 +
        ay ** 2
    )

    acceleration_magnitude = sqrt(
        acceleration_squared
    )

    # Determine whether acceleration is directly
    # opposite to the current velocity.
    #
    # This is the braking case represented by our
    # current scalar vehicle model.
    velocity_dot_acceleration = (
        vx * ax +
        vy * ay
    )

    cross_product = (
        vx * ay -
        vy * ax
    )

    is_direct_braking = (
        acceleration_magnitude > 0
        and velocity_dot_acceleration < 0
        and abs(cross_product) < 1e-12
    )

    motion_horizon = time_horizon

    if is_direct_braking:

        stopping_time = (
            speed /
            acceleration_magnitude
        )

        motion_horizon = min(
            time_horizon,
            stopping_time
        )

    # Distance squared is minimized when:
    #
    # r(t) · v(t) = 0
    #
    # which gives:
    #
    # 1.5(v·a)t²
    # + (v·v + r·a)t
    # + r·v = 0

    r_dot_v = (
        x * vx +
        y * vy
    )

    r_dot_a = (
        x * ax +
        y * ay
    )

    v_dot_a = (
        vx * ax +
        vy * ay
    )

    coefficient_a = (
        1.5 *
        v_dot_a
    )

    coefficient_b = (
        velocity_squared +
        r_dot_a
    )

    coefficient_c = r_dot_v

    candidates = [
        0.0,
        motion_horizon
    ]

    epsilon = 1e-12

    # Linear case.
    if abs(coefficient_a) < epsilon:

        if abs(coefficient_b) >= epsilon:

            candidate = (
                -coefficient_c /
                coefficient_b
            )

            if (
                0 <= candidate <= motion_horizon
            ):
                candidates.append(
                    candidate
                )

    # Quadratic case.
    else:

        discriminant = (
            coefficient_b ** 2
            -
            4 *
            coefficient_a *
            coefficient_c
        )

        if discriminant >= 0:

            sqrt_discriminant = sqrt(
                discriminant
            )

            candidate_1 = (
                -coefficient_b -
                sqrt_discriminant
            ) / (
                2 *
                coefficient_a
            )

            candidate_2 = (
                -coefficient_b +
                sqrt_discriminant
            ) / (
                2 *
                coefficient_a
            )

            for candidate in (
                candidate_1,
                candidate_2
            ):

                if (
                    0 <= candidate <= motion_horizon
                ):
                    candidates.append(
                        candidate
                    )

    best_time = 0.0
    best_distance = float("inf")

    for candidate in candidates:

        future_x = (
            x
            +
            vx * candidate
            +
            0.5 *
            ax *
            candidate ** 2
        )

        future_y = (
            y
            +
            vy * candidate
            +
            0.5 *
            ay *
            candidate ** 2
        )

        distance = sqrt(
            future_x ** 2 +
            future_y ** 2
        )

        if distance < best_distance:

            best_distance = distance
            best_time = candidate

    return (
        round(best_time, 3),
        round(best_distance, 3)
    )