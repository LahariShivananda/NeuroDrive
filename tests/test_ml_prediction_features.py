from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState
from backend.risk.risk_engine import assess_vehicle_threat
from ml.features import extract_vehicle_features


def test_prediction_features_match_risk_engine():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    vehicle = VehicleState(
        vehicle_id="TEST",
        position=(20.0, 0.0),
        velocity=(5.0, 0.0),
        acceleration=0.0,
        heading=0.0
    )

    ego_state = VehicleState(
        vehicle_id="EGO",
        position=ego.position,
        velocity=ego.velocity,
        acceleration=ego.acceleration
    )

    threat = assess_vehicle_threat(
        ego_state=ego_state,
        vehicle_state=vehicle
    )

    features = extract_vehicle_features(
        ego=ego,
        vehicle=vehicle
    )

    assert threat is not None

    assert (
        features.minimum_predicted_distance
        == threat.minimum_distance
    )

    assert (
        features.time_to_closest_approach
        == threat.time_to_closest_approach
    )


def test_prediction_features_can_be_missing():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    vehicle = VehicleState(
        vehicle_id="TEST",
        position=None,
        velocity=None
    )

    features = extract_vehicle_features(
        ego=ego,
        vehicle=vehicle
    )

    assert features.minimum_predicted_distance is None
    assert features.time_to_closest_approach is None