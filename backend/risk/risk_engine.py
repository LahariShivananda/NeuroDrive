from dataclasses import dataclass
from enum import Enum
from math import sqrt
from typing import List, Optional, Tuple

from backend.models.vehicle import VehicleState
from backend.prediction.trajectory import (
    PredictedPosition,
    calculate_closest_approach_with_acceleration_vector
)

class RiskLevel(Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class ConflictResult:
    """
    Result of comparing two predicted trajectories.
    """

    minimum_distance: float
    time_to_closest_approach: float
    risk_level: RiskLevel


@dataclass
class VehicleThreat:
    """
    Risk assessment for one surrounding vehicle.
    """

    vehicle_id: str
    risk_level: RiskLevel
    minimum_distance: float
    time_to_closest_approach: float
    confidence: float


def risk_priority(
    risk_level: RiskLevel
) -> int:
    """
    Convert risk level into a sortable priority.
    """

    priorities = {
        RiskLevel.LOW: 0,
        RiskLevel.MEDIUM: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3
    }

    return priorities[risk_level]

def _get_acceleration_vector(
    state: VehicleState
) -> Tuple[float, float]:
    """
    Convert a vehicle's scalar longitudinal acceleration
    into a two-dimensional acceleration vector.

    The scalar acceleration acts along the vehicle's
    current direction of travel.

    Returns:

        (ax, ay)

    A vehicle with unavailable acceleration is treated
    as having zero acceleration.
    """

    if state.velocity is None:
        return (0.0, 0.0)

    if state.acceleration is None:
        return (0.0, 0.0)

    vx, vy = state.velocity

    speed = sqrt(
        vx ** 2 +
        vy ** 2
    )

    if speed == 0:
        return (0.0, 0.0)

    acceleration = state.acceleration

    acceleration_x = (
        acceleration *
        vx /
        speed
    )

    acceleration_y = (
        acceleration *
        vy /
        speed
    )

    return (
        acceleration_x,
        acceleration_y
    )


def assess_vehicle_threat(
    ego_state: VehicleState,
    vehicle_state: VehicleState,
    time_horizon: float = 5.0,
    interval: float = 0.5
) -> Optional[VehicleThreat]:
    """
    Assess the collision risk of one surrounding vehicle.

    The surrounding vehicle's position is already expressed
    relative to the ego vehicle.

    Therefore, its future relative position is calculated
    directly using relative velocity.

    The exact closest approach is calculated analytically
    instead of relying only on discrete trajectory samples.
    """

    if vehicle_state.position is None:
        return None

    if vehicle_state.velocity is None:
        return None

    if time_horizon <= 0:
        raise ValueError(
            "time_horizon must be positive"
        )

    if interval <= 0:
        raise ValueError(
            "interval must be positive"
        )

    # Calculate relative velocity.
    relative_velocity = (
        vehicle_state.velocity[0] -
        ego_state.velocity[0],

        vehicle_state.velocity[1] -
        ego_state.velocity[1]
    )

    # Convert each vehicle's scalar longitudinal
    # acceleration into a two-dimensional vector.
    ego_acceleration_vector = _get_acceleration_vector(
        ego_state
    )

    vehicle_acceleration_vector = _get_acceleration_vector(
        vehicle_state
    )

    # Relative acceleration:
    #
    # a_relative =
    #     a_vehicle -
    #     a_ego
    #
    # Vector subtraction is required because the two
    # vehicles may have different headings.
    relative_acceleration = (
        vehicle_acceleration_vector[0] -
        ego_acceleration_vector[0],

        vehicle_acceleration_vector[1] -
        ego_acceleration_vector[1]
    )

    closest_approach = (
        calculate_closest_approach_with_acceleration_vector(
            position=vehicle_state.position,
            velocity=relative_velocity,
            acceleration=relative_acceleration,
            time_horizon=time_horizon
        )
    )

    if closest_approach is None:
        return None

    time_to_closest_approach, minimum_distance = (
        closest_approach
    )

    risk = evaluate_risk(
        minimum_distance,
        time_to_closest_approach
    )

    return VehicleThreat(
        vehicle_id=vehicle_state.vehicle_id,
        risk_level=risk,
        minimum_distance=minimum_distance,
        time_to_closest_approach=time_to_closest_approach,
        confidence=vehicle_state.confidence
    )


def assess_all_threats(
    ego_state: VehicleState,
    surrounding_vehicles: List[VehicleState],
    time_horizon: float = 5.0,
    interval: float = 0.5
) -> List[VehicleThreat]:
    """
    Assess all nearby vehicles and return threats
    sorted from highest to lowest priority.
    """

    threats = []

    for vehicle in surrounding_vehicles:

        threat = assess_vehicle_threat(
            ego_state=ego_state,
            vehicle_state=vehicle,
            time_horizon=time_horizon,
            interval=interval
        )

        if threat is not None:
            threats.append(threat)

    threats.sort(
        key=lambda threat: (
            risk_priority(threat.risk_level),
            -threat.time_to_closest_approach
        ),
        reverse=True
    )

    return threats


def get_primary_threat(
    threats: List[VehicleThreat]
) -> Optional[VehicleThreat]:
    """
    Return the most important current threat.
    """

    if not threats:
        return None

    return threats[0]


def calculate_distance(
    position_a: Tuple[float, float],
    position_b: Tuple[float, float]
) -> float:
    """
    Calculate Euclidean distance between two positions.
    """

    dx = position_a[0] - position_b[0]
    dy = position_a[1] - position_b[1]

    return sqrt(
        dx ** 2 +
        dy ** 2
    )


def evaluate_risk(
    minimum_distance: float,
    time_to_conflict: float
) -> RiskLevel:

    # Predicted collision or extremely close conflict.
    if minimum_distance <= 3:
        return RiskLevel.CRITICAL

    # Very dangerous situation with little time to react.
    if minimum_distance <= 6 and time_to_conflict <= 3:
        return RiskLevel.HIGH

    # Potentially dangerous situation.
    if minimum_distance <= 12 and time_to_conflict <= 5:
        return RiskLevel.MEDIUM

    return RiskLevel.LOW


def detect_conflict(
    ego_trajectory: List[PredictedPosition],
    vehicle_trajectory: List[PredictedPosition]
) -> ConflictResult:
    """
    Compare two trajectories and find their closest
    predicted separation.

    This remains a generic trajectory-comparison
    utility and is independent of the high-level
    ego-relative risk calculation.
    """

    if not ego_trajectory:
        raise ValueError(
            "Ego trajectory cannot be empty"
        )

    if not vehicle_trajectory:
        raise ValueError(
            "Vehicle trajectory cannot be empty"
        )

    minimum_distance = float("inf")
    time_to_closest_approach = 0.0

    for ego_point in ego_trajectory:

        for vehicle_point in vehicle_trajectory:

            if abs(
                ego_point.timestamp -
                vehicle_point.timestamp
            ) > 0.001:
                continue

            distance = calculate_distance(
                ego_point.position,
                vehicle_point.position
            )

            if distance < minimum_distance:

                minimum_distance = distance

                time_to_closest_approach = (
                    ego_point.timestamp
                )

    if minimum_distance == float("inf"):
        raise ValueError(
            "Trajectories do not contain matching timestamps"
        )

    risk = evaluate_risk(
        minimum_distance,
        time_to_closest_approach
    )

    return ConflictResult(
        minimum_distance=round(
            minimum_distance,
            3
        ),
        time_to_closest_approach=round(
            time_to_closest_approach,
            3
        ),
        risk_level=risk
    )