from dataclasses import dataclass
from typing import Optional

from backend.risk.risk_engine import assess_vehicle_threat

from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState
from backend.perception.situation import (
    VehicleSituation,
    assess_vehicle_situation
)
from backend.prediction.ttc import (
    calculate_time_to_collision
)


@dataclass
class VehicleFeatures:
    """
    Numerical features used by the ML layer
    to represent one surrounding vehicle.
    """

    distance: Optional[float]

    relative_speed: Optional[float]

    closing_speed: Optional[float]

    ttc: Optional[float]

    heading_difference: Optional[float]

    minimum_predicted_distance: Optional[float] = None
    time_to_closest_approach: Optional[float] = None
    confidence: float = 1.0


def extract_vehicle_features(
    ego: EgoVehicleState,
    vehicle: VehicleState,
    previous: Optional[VehicleState] = None
) -> VehicleFeatures:
    """
    Extract numerical ML features from the existing
    NeuroDrive perception and prediction layers.

    Existing calculations are reused rather than
    duplicated here.
    """

    situation: VehicleSituation = (
        assess_vehicle_situation(
            ego=ego,
            current=vehicle,
            previous=previous
        )
    )

    distance = None

    if situation.relative_position_xy is not None:

        x, y = situation.relative_position_xy

        distance = (
            x ** 2 +
            y ** 2
        ) ** 0.5

        distance = round(
            distance,
            3
        )

    ttc = calculate_time_to_collision(
        ego_state=VehicleState(
            vehicle_id="EGO",
            position=ego.position,
            velocity=ego.velocity
        ),
        vehicle_state=vehicle
    )
    threat = assess_vehicle_threat(
    ego_state=VehicleState(
        vehicle_id="EGO",
        position=ego.position,
        velocity=ego.velocity,
        acceleration=ego.acceleration
    ),
    vehicle_state=vehicle
    )

    return VehicleFeatures(
        distance=distance,

        relative_speed=(
            situation.relative_speed
        ),

        closing_speed=(
            situation.closing_speed
        ),

        ttc=ttc,

        heading_difference=(
            situation.heading_difference
        ),

        minimum_predicted_distance=(
            threat.minimum_distance
            if threat is not None
            else None
        ),

        time_to_closest_approach=(
            threat.time_to_closest_approach
            if threat is not None
            else None
        ),

        confidence=vehicle.confidence
    )

def to_feature_vector(
    features: VehicleFeatures
) -> list[float]:
    """
    Convert VehicleFeatures into a fixed numerical
    vector suitable for ML processing.

    Missing values are represented as 0.0.
    """

    return [
        features.distance if features.distance is not None else 0.0,
        features.relative_speed if features.relative_speed is not None else 0.0,
        features.closing_speed if features.closing_speed is not None else 0.0,
        features.ttc if features.ttc is not None else 0.0,
        features.heading_difference if features.heading_difference is not None else 0.0,
        (
            features.minimum_predicted_distance
            if features.minimum_predicted_distance is not None
            else 0.0
        ),
        (
            features.time_to_closest_approach
            if features.time_to_closest_approach is not None
            else 0.0
        ),
        features.confidence
    ]

def dataset_to_feature_vectors(
    dataset
) -> list[list[float]]:
    """
    Convert a collection of DatasetSample objects
    into ML-ready numerical feature vectors.
    """

    return [
        to_feature_vector(sample.features)
        for sample in dataset
    ]