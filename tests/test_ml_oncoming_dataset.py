from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    generate_oncoming_vehicle
)


def test_build_oncoming_dataset():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicles = [
        generate_oncoming_vehicle(
            vehicle_id="ONCOMING-1",
            distance=50.0,
            speed=10.0
        ),
        generate_oncoming_vehicle(
            vehicle_id="ONCOMING-2",
            distance=20.0,
            speed=10.0
        )
    ]

    dataset = create_labelled_dataset(
        ego=ego,
        vehicles=vehicles
    )

    assert len(dataset) == 2
    assert dataset[0].label == RiskLevel.CRITICAL
    assert dataset[1].label == RiskLevel.CRITICAL