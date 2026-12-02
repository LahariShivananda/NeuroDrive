from enum import Enum
from typing import Optional, Tuple

from backend.models.vehicle import VehicleState
from backend.perception.heading import (
    HeadingRelation,
    classify_heading_relation
)


class RelativePosition(Enum):
    """
    Position of another vehicle relative to the ego vehicle.
    """

    FRONT = "FRONT"
    REAR = "REAR"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    FRONT_LEFT = "FRONT_LEFT"
    FRONT_RIGHT = "FRONT_RIGHT"
    REAR_LEFT = "REAR_LEFT"
    REAR_RIGHT = "REAR_RIGHT"
    UNKNOWN = "UNKNOWN"


class MotionRelation(Enum):
    """
    Relationship between another vehicle's movement
    and the ego vehicle.
    """

    SAME_DIRECTION = "SAME_DIRECTION"
    ONCOMING = "ONCOMING"
    CROSSING = "CROSSING"
    APPROACHING = "APPROACHING"
    MOVING_AWAY = "MOVING_AWAY"
    STATIONARY = "STATIONARY"
    UNKNOWN = "UNKNOWN"


def classify_relative_position(
    position: Optional[Tuple[float, float]]
) -> RelativePosition:
    """
    Determine where a vehicle is located relative to ego.

    Coordinate convention:

        x > 0  -> front
        x < 0  -> rear
        y > 0  -> left
        y < 0  -> right
    """

    if position is None:
        return RelativePosition.UNKNOWN

    x, y = position

    lateral_threshold = 3.0
    longitudinal_threshold = 3.0

    front = x > longitudinal_threshold
    rear = x < -longitudinal_threshold
    left = y > lateral_threshold
    right = y < -lateral_threshold

    if front and left:
        return RelativePosition.FRONT_LEFT

    if front and right:
        return RelativePosition.FRONT_RIGHT

    if rear and left:
        return RelativePosition.REAR_LEFT

    if rear and right:
        return RelativePosition.REAR_RIGHT

    if front:
        return RelativePosition.FRONT

    if rear:
        return RelativePosition.REAR

    if left:
        return RelativePosition.LEFT

    if right:
        return RelativePosition.RIGHT

    return RelativePosition.UNKNOWN


def classify_motion(
    current: VehicleState,
    previous: Optional[VehicleState],
    ego_speed: float = 0.0,
    ego_heading: Optional[float] = None
) -> MotionRelation:
    """
    Estimate how another vehicle is moving relative to ego.

    Classification uses:

    1. Current speed for stationary detection.
    2. Change in distance for approaching/moving away.
    3. Relative heading for same-direction/oncoming/crossing.

    ego_heading is optional to preserve compatibility with
    callers that only have the previous API.
    """

    if current.speed is None:
        return MotionRelation.UNKNOWN

    # --------------------------------------------------
    # Stationary vehicle
    # --------------------------------------------------

    if current.speed < 1.0:
        return MotionRelation.STATIONARY

    # --------------------------------------------------
    # Position-based motion
    #
    # This is the strongest signal for determining
    # whether the vehicle is getting closer or farther.
    # --------------------------------------------------

    if (
        previous is not None
        and current.position is not None
        and previous.position is not None
    ):

        current_x, current_y = current.position
        previous_x, previous_y = previous.position

        previous_distance = (
            previous_x ** 2 +
            previous_y ** 2
        ) ** 0.5

        current_distance = (
            current_x ** 2 +
            current_y ** 2
        ) ** 0.5

        distance_change = (
            current_distance -
            previous_distance
        )

        if distance_change < -1.0:
            return MotionRelation.APPROACHING

        if distance_change > 1.0:
            return MotionRelation.MOVING_AWAY

    # --------------------------------------------------
    # Heading-based classification
    #
    # Requires both ego and vehicle headings.
    # --------------------------------------------------

    if (
        ego_heading is not None
        and current.heading is not None
    ):

        heading_relation = classify_heading_relation(
            ego_heading,
            current.heading
        )

        if heading_relation == HeadingRelation.SAME_DIRECTION:
            return MotionRelation.SAME_DIRECTION

        if heading_relation == HeadingRelation.ONCOMING:
            return MotionRelation.ONCOMING

        if heading_relation == HeadingRelation.PERPENDICULAR:
            return MotionRelation.CROSSING

    # --------------------------------------------------
    # Backward-compatible behavior
    #
    # If ego heading is unavailable, use the previous
    # heading interpretation.
    # --------------------------------------------------

    if current.heading is not None:

        heading = current.heading % 360

        if 135 <= heading <= 225:
            return MotionRelation.ONCOMING

        if heading <= 45 or heading >= 315:
            return MotionRelation.SAME_DIRECTION

    return MotionRelation.UNKNOWN