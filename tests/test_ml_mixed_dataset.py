from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    generate_front_vehicle,
    generate_rear_vehicle,
    generate_oncoming_vehicle,
    generate_crossing_vehicle
)


def test_create_labelled_dataset_from_mixed_geometries():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicles = [
        generate_front_vehicle(
            vehicle_id="FRONT-1",
            distance=30.0,
            speed=10.0
        ),
        generate_rear_vehicle(
            vehicle_id="REAR-1",
            distance=20.0,
            speed=10.0
        ),
        generate_oncoming_vehicle(
            vehicle_id="ONCOMING-1",
            distance=20.0,
            speed=10.0
        ),
        generate_crossing_vehicle(
            vehicle_id="CROSSING-1",
            x_distance=20.0,
            y_distance=20.0,
            speed=10.0
        )
    ]

    dataset = create_labelled_dataset(
        ego=ego,
        vehicles=vehicles
    )

    assert len(dataset) == 4
    assert dataset[0].label == RiskLevel.LOW
    assert dataset[1].label == RiskLevel.LOW
    assert dataset[2].label == RiskLevel.CRITICAL
    assert dataset[3].label == RiskLevel.CRITICAL