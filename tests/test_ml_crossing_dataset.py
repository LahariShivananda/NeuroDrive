from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    generate_crossing_vehicle
)


def test_build_crossing_dataset():
    ego = EgoVehicleState(
        position=(20.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicles = [
        generate_crossing_vehicle(
            vehicle_id="CROSSING-1",
            x_distance=20.0,
            y_distance=20.0,
            speed=10.0
        ),
        generate_crossing_vehicle(
            vehicle_id="CROSSING-2",
            x_distance=20.0,
            y_distance=5.0,
            speed=10.0
        )
    ]

    dataset = create_labelled_dataset(
        ego=ego,
        vehicles=vehicles
    )

    assert len(dataset) == 2
    assert dataset[0].label == RiskLevel.CRITICAL
    assert dataset[1].label == RiskLevel.MEDIUM