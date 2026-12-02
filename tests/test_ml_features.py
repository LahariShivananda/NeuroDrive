from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from ml.features import (
    VehicleFeatures,
    extract_vehicle_features
)


def test_extract_vehicle_features_for_closing_vehicle():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(50.0, 0.0),
        velocity=(5.0, 0.0),
        heading=0.0,
        confidence=0.9
    )

    features = extract_vehicle_features(
        ego=ego,
        vehicle=vehicle
    )

    assert isinstance(
        features,
        VehicleFeatures
    )

    assert features.distance == 50.0

    assert features.relative_speed == 5.0

    assert features.closing_speed == 5.0

    assert features.ttc == 10.0

    assert features.heading_difference == 0.0

    assert features.confidence == 0.9


def test_extract_vehicle_features_for_side_by_side_vehicle():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = VehicleState(
        vehicle_id="V002",
        position=(0.0, 10.0),
        velocity=(10.0, 0.0),
        heading=0.0
    )

    features = extract_vehicle_features(
        ego=ego,
        vehicle=vehicle
    )

    assert features.distance == 10.0

    assert features.relative_speed == 0.0

    assert features.closing_speed == 0.0

    assert features.ttc is None


def test_extract_vehicle_features_without_position():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V003",
        position=None,
        velocity=(5.0, 0.0)
    )

    features = extract_vehicle_features(
        ego=ego,
        vehicle=vehicle
    )

    assert features.distance is None

    assert features.relative_speed is None    

    assert features.closing_speed is None

    assert features.ttc is None