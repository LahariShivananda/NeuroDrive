from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from ml.features import extract_vehicle_features


def test_features_preserve_missing_ttc():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=(0.0, 20.0),
        velocity=(0.0, 10.0)
    )

    features = extract_vehicle_features(
        ego=ego,
        vehicle=vehicle
    )

    assert features.distance == 20.0
    assert features.ttc is None


def test_features_preserve_missing_position():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V2",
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