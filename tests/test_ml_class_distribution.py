from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    generate_front_vehicle
)


def test_dataset_contains_all_risk_classes():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicles = [
        generate_front_vehicle(
            vehicle_id="LOW",
            distance=30.0,
            speed=10.0
        ),
        generate_front_vehicle(
            vehicle_id="MEDIUM",
            distance=8.0,
            speed=10.0
        ),
        generate_front_vehicle(
            vehicle_id="HIGH",
            distance=4.0,
            speed=10.0
        ),
        generate_front_vehicle(
            vehicle_id="CRITICAL",
            distance=2.0,
            speed=10.0
        )
    ]

    dataset = create_labelled_dataset(
        ego=ego,
        vehicles=vehicles
    )

    labels = {sample.label for sample in dataset}

    assert labels == {
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL
    }