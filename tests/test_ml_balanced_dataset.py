from collections import Counter

from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import build_balanced_synthetic_dataset


def test_build_balanced_synthetic_dataset_returns_equal_class_counts():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_balanced_synthetic_dataset(
        ego=ego,
        samples_per_class=25,
        seed=42
    )

    counts = Counter(
        sample.label
        for sample in dataset
    )

    assert len(dataset) == 100

    assert counts[RiskLevel.LOW] == 25
    assert counts[RiskLevel.MEDIUM] == 25
    assert counts[RiskLevel.HIGH] == 25
    assert counts[RiskLevel.CRITICAL] == 25

def test_build_balanced_synthetic_dataset_is_reproducible():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset_1 = build_balanced_synthetic_dataset(
        ego=ego,
        samples_per_class=10,
        seed=42
    )

    dataset_2 = build_balanced_synthetic_dataset(
        ego=ego,
        samples_per_class=10,
        seed=42
    )

    features_1 = [
        sample.features
        for sample in dataset_1
    ]

    features_2 = [
        sample.features
        for sample in dataset_2
    ]

    labels_1 = [
        sample.label
        for sample in dataset_1
    ]

    labels_2 = [
        sample.label
        for sample in dataset_2
    ]

    assert features_1 == features_2
    assert labels_1 == labels_2

def test_build_balanced_synthetic_dataset_contains_diverse_features():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_balanced_synthetic_dataset(
        ego=ego,
        samples_per_class=25,
        seed=42
    )

    distances = {
        sample.features.distance
        for sample in dataset
        if sample.features.distance is not None
    }

    relative_speeds = {
        sample.features.relative_speed
        for sample in dataset
        if sample.features.relative_speed is not None
    }

    assert len(distances) >= 50
    assert len(relative_speeds) >= 50