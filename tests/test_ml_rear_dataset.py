from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    generate_rear_vehicle
)


def test_build_rear_dataset():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicles = [
        generate_rear_vehicle(
            vehicle_id="REAR-1",
            distance=20.0,
            speed=10.0
        ),
        generate_rear_vehicle(
            vehicle_id="REAR-2",
            distance=5.0,
            speed=20.0
        )
    ]

    dataset = create_labelled_dataset(
        ego=ego,
        vehicles=vehicles
    )

    assert len(dataset) == 2
    assert dataset[0].label == RiskLevel.LOW
    assert dataset[1].label == RiskLevel.CRITICAL