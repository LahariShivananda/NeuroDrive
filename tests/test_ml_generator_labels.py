from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    calculate_dataset_label,
    generate_front_vehicle,
    generate_oncoming_vehicle
)


def test_front_vehicle_can_produce_low_risk():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = generate_front_vehicle(
        vehicle_id="V1",
        distance=30.0,
        speed=12.0
    )

    label = calculate_dataset_label(
        ego=ego,
        vehicle=vehicle
    )

    assert label == RiskLevel.LOW


def test_oncoming_vehicle_can_produce_critical_risk():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = generate_oncoming_vehicle(
        vehicle_id="V2",
        distance=20.0,
        speed=10.0
    )

    label = calculate_dataset_label(
        ego=ego,
        vehicle=vehicle
    )

    assert label == RiskLevel.CRITICAL