from sklearn.model_selection import train_test_split

from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel
from ml.dataset import build_balanced_synthetic_dataset
from ml.features import dataset_to_feature_vectors
from ml.model import RiskModel


def test_risk_model_feature_importance():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    dataset = build_balanced_synthetic_dataset(
        ego=ego,
        samples_per_class=100,
        seed=42
    )

    features = dataset_to_feature_vectors(dataset)
    labels = [
        sample.label.value
        for sample in dataset
    ]

    (
        train_features,
        test_features,
        train_labels,
        _
    ) = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels
    )

    train_labels = [
        RiskLevel(label)
        for label in train_labels
    ]

    model = RiskModel()

    model.train(
        features=train_features,
        labels=train_labels
    )

    feature_names = [
        "distance",
        "relative_speed",
        "closing_speed",
        "ttc",
        "heading_difference",
        "minimum_predicted_distance",
        "time_to_closest_approach",
        "confidence"
    ]

    importances = model._model.feature_importances_

    print("\nFeature Importance:")

    for name, importance in sorted(
        zip(feature_names, importances),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{name:20s}: {importance:.4f}")

    assert len(importances) == 8
    assert abs(sum(importances) - 1.0) < 1e-6