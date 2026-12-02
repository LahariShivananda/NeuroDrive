from enum import Enum


class HeadingRelation(Enum):
    """
    Relationship between the heading of another vehicle
    and the heading of the ego vehicle.
    """

    SAME_DIRECTION = "SAME_DIRECTION"
    ONCOMING = "ONCOMING"
    PERPENDICULAR = "PERPENDICULAR"
    UNKNOWN = "UNKNOWN"


def normalize_heading(
    heading: float
) -> float:
    """
    Normalize a heading into the range [0, 360).
    """

    return heading % 360


def calculate_heading_difference(
    ego_heading: float,
    vehicle_heading: float
) -> float:
    """
    Calculate the smallest absolute angular difference
    between two headings.

    Result is in the range [0, 180].
    """

    ego_heading = normalize_heading(
        ego_heading
    )

    vehicle_heading = normalize_heading(
        vehicle_heading
    )

    difference = abs(
        vehicle_heading - ego_heading
    )

    if difference > 180:
        difference = 360 - difference

    return difference


def classify_heading_relation(
    ego_heading: float,
    vehicle_heading: float
) -> HeadingRelation:
    """
    Classify another vehicle's heading relative
    to the ego vehicle.

    Approximate interpretation:

        0°       -> same direction
        180°     -> oncoming
        90°      -> perpendicular
    """

    difference = calculate_heading_difference(
        ego_heading,
        vehicle_heading
    )

    if difference <= 45:
        return HeadingRelation.SAME_DIRECTION

    if difference >= 135:
        return HeadingRelation.ONCOMING

    if 67.5 <= difference <= 112.5:
        return HeadingRelation.PERPENDICULAR

    return HeadingRelation.UNKNOWN