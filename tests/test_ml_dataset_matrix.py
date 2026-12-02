from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    generate_front_vehicle
)
from ml.features import dataset_to_feature_vectors


def test_dataset_to_feature_vectors():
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

    vectors = dataset_to_feature_vectors(dataset)

    assert len(vectors) == 2
    assert len(vectors[0]) == 8
    assert len(vectors[1]) == 8

    assert vectors[0][0] == 30.0
    assert vectors[1][0] == 4.0