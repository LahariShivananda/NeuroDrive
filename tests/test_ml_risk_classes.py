from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    calculate_dataset_label,
    generate_front_vehicle
)


def test_front_vehicle_generates_all_risk_classes():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    cases = [
        (30.0, 10.0, RiskLevel.LOW),
        (8.0, 10.0, RiskLevel.MEDIUM),
        (4.0, 10.0, RiskLevel.HIGH),
        (2.0, 10.0, RiskLevel.CRITICAL),
    ]

    for distance, speed, expected_label in cases:
        vehicle = generate_front_vehicle(
            vehicle_id=f"V-{distance}",
            distance=distance,
            speed=speed
        )

        label = calculate_dataset_label(
            ego=ego,
            vehicle=vehicle
        )

        assert label == expected_label