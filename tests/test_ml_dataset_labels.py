from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    dataset_to_labels,
    generate_front_vehicle
)


def test_dataset_to_labels():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicles = [
        generate_front_vehicle(
            vehicle_id="V1",
            distance=30.0,
            speed=10.0
        ),
        generate_front_vehicle(
            vehicle_id="V2",
            distance=4.0,
            speed=10.0
        )
    ]

    dataset = create_labelled_dataset(
        ego=ego,
        vehicles=vehicles
    )

    labels = dataset_to_labels(dataset)

    assert labels == [
        RiskLevel.LOW,
        RiskLevel.HIGH
    ]