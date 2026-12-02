from dataclasses import dataclass
from typing import Optional, Tuple

from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.perception.direction import (
    MotionRelation,
    RelativePosition,
    classify_motion,
    classify_relative_position
)

from backend.perception.heading import (
    HeadingRelation,
    calculate_heading_difference,
    classify_heading_relation
)

from backend.perception.relative_motion import (
    RelativeMotion,
    calculate_relative_motion
)


@dataclass
class VehicleSituation:
    """
    Complete perception result for one nearby vehicle.

    This object combines position, heading and relative-motion
    information into one representation.
    """

    vehicle_id: str

    relative_position: RelativePosition

    heading_relation: HeadingRelation

    motion_relation: MotionRelation

    relative_position_xy: Optional[Tuple[float, float]]

    relative_velocity: Optional[Tuple[float, float]]

    relative_speed: Optional[float]

    closing_speed: Optional[float]

    heading_difference: Optional[float]

    confidence: float


def assess_vehicle_situation(
    ego: EgoVehicleState,
    current: VehicleState,
    previous: Optional[VehicleState] = None
) -> VehicleSituation:
    """
    Build a complete perception-level situation
    for one nearby vehicle.
    """

    relative_motion = calculate_relative_motion(
        ego,
        current
    )

    relative_position = classify_relative_position(
        relative_motion.relative_position
    )

    if (
        ego.heading is not None
        and current.heading is not None
    ):
        heading_relation = classify_heading_relation(
            ego.heading,
            current.heading
        )

        heading_difference = (
            calculate_heading_difference(
                ego.heading,
                current.heading
            )
        )

    else:
        heading_relation = HeadingRelation.UNKNOWN
        heading_difference = None

    motion_relation = classify_motion(
        current=current,
        previous=previous,
        ego_speed=ego.speed,
        ego_heading=ego.heading
    )

    return VehicleSituation(
        vehicle_id=current.vehicle_id,

        relative_position=relative_position,

        heading_relation=heading_relation,

        motion_relation=motion_relation,

        relative_position_xy=(
            relative_motion.relative_position
        ),

        relative_velocity=(
            relative_motion.relative_velocity
        ),

        relative_speed=(
            relative_motion.relative_speed
        ),

        closing_speed=(
            relative_motion.closing_speed
        ),

        heading_difference=heading_difference,

        confidence=current.confidence
    )