from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    create_labelled_dataset,
    dataset_to_labels,
    generate_front_vehicle
)
from ml.features import dataset_to_feature_vectors


def test_training_data_features_and_labels_are_aligned():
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

    features = dataset_to_feature_vectors(dataset)
    labels = dataset_to_labels(dataset)

    assert len(features) == len(labels)

    assert features[0][0] == 30.0
    assert labels[0] == RiskLevel.LOW

    assert features[1][0] == 4.0
    assert labels[1] == RiskLevel.HIGH

    assert features[2][0] == 2.0
    assert labels[2] == RiskLevel.CRITICAL