from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    generate_labelled_sample,
    generate_rear_vehicle,
    generate_oncoming_vehicle,
    generate_crossing_vehicle
)


def test_rear_vehicle_labelled_sample():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = generate_rear_vehicle(
        vehicle_id="REAR-1",
        distance=20.0,
        speed=10.0
    )

    sample = generate_labelled_sample(
        ego=ego,
        vehicle=vehicle
    )

    assert sample.vehicle_id == "REAR-1"
    assert sample.label == RiskLevel.LOW


def test_oncoming_vehicle_labelled_sample():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = generate_oncoming_vehicle(
        vehicle_id="ONCOMING-1",
        distance=20.0,
        speed=10.0
    )

    sample = generate_labelled_sample(
        ego=ego,
        vehicle=vehicle
    )

    assert sample.vehicle_id == "ONCOMING-1"
    assert sample.label == RiskLevel.CRITICAL


def test_crossing_vehicle_labelled_sample():
    ego = EgoVehicleState(
        position=(20.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = generate_crossing_vehicle(
        vehicle_id="CROSSING-1",
        x_distance=20.0,
        y_distance=20.0,
        speed=10.0
    )

    sample = generate_labelled_sample(
        ego=ego,
        vehicle=vehicle
    )

    assert sample.vehicle_id == "CROSSING-1"
    assert sample.label == RiskLevel.CRITICAL