from backend.models.ego import EgoVehicleState

from ml.dataset import build_balanced_synthetic_dataset
from ml.features import dataset_to_feature_vectors
from ml.dataset import dataset_to_labels


def test_balanced_dataset_can_be_converted_to_training_data():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_balanced_synthetic_dataset(
        ego=ego,
        samples_per_class=10,
        seed=42
    )

    features = dataset_to_feature_vectors(dataset)
    labels = dataset_to_labels(dataset)

    assert len(features) == 40
    assert len(labels) == 40

    assert all(len(vector) == 8 for vector in features)

    for vector, label in zip(features, labels):
        assert vector is not None
        assert label is not None