from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    DatasetSample,
    create_dataset
)


def test_create_dataset_from_multiple_vehicles():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicles = [
        VehicleState(
            vehicle_id="V001",
            position=(50.0, 0.0),
            velocity=(5.0, 0.0),
            heading=0.0
        ),
        VehicleState(
            vehicle_id="V002",
            position=(0.0, 10.0),
            velocity=(10.0, 0.0),
            heading=0.0
        )
    ]

    labels = [
        RiskLevel.HIGH,
        RiskLevel.LOW
    ]

    dataset = create_dataset(
        ego=ego,
        vehicles=vehicles,
        labels=labels
    )

    assert len(dataset) == 2

    assert all(
        isinstance(sample, DatasetSample)
        for sample in dataset
    )

    assert dataset[0].vehicle_id == "V001"
    assert dataset[0].label == RiskLevel.HIGH

    assert dataset[1].vehicle_id == "V002"
    assert dataset[1].label == RiskLevel.LOW


def test_create_dataset_rejects_mismatched_labels():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicles = [
        VehicleState(
            vehicle_id="V001",
            position=(30.0, 0.0),
            velocity=(5.0, 0.0)
        ),
        VehicleState(
            vehicle_id="V002",
            position=(40.0, 0.0),
            velocity=(5.0, 0.0)
        )
    ]

    labels = [
        "HIGH"
    ]

    try:
        create_dataset(
            ego=ego,
            vehicles=vehicles,
            labels=labels
        )
        assert False
    except ValueError:
        pass