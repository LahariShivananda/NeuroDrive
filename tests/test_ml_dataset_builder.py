from backend.models.ego import EgoVehicleState

from ml.dataset import build_synthetic_dataset


def test_build_synthetic_dataset_returns_requested_number_of_samples():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_synthetic_dataset(
        ego=ego,
        sample_count=20
    )

    assert len(dataset) == 20

    for sample in dataset:
        assert sample.vehicle_id
        assert sample.features is not None
        assert sample.label is not None

def test_build_synthetic_dataset_contains_multiple_traffic_geometries():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_synthetic_dataset(
        ego=ego,
        sample_count=20
    )

    vehicle_ids = [
        sample.vehicle_id
        for sample in dataset
    ]

    assert len(vehicle_ids) == 20
    assert len(set(vehicle_ids)) == 20

def test_build_synthetic_dataset_contains_varied_distances():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_synthetic_dataset(
        ego=ego,
        sample_count=20
    )

    distances = {
        sample.features.distance
        for sample in dataset
        if sample.features.distance is not None
    }

    assert len(distances) > 4

def test_build_synthetic_dataset_is_reproducible_with_same_seed():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset_1 = build_synthetic_dataset(
        ego=ego,
        sample_count=20,
        seed=42
    )

    dataset_2 = build_synthetic_dataset(
        ego=ego,
        sample_count=20,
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

def test_build_synthetic_dataset_changes_with_different_seed():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset_1 = build_synthetic_dataset(
        ego=ego,
        sample_count=20,
        seed=42
    )

    dataset_2 = build_synthetic_dataset(
        ego=ego,
        sample_count=20,
        seed=99
    )

    features_1 = [
        sample.features
        for sample in dataset_1
    ]

    features_2 = [
        sample.features
        for sample in dataset_2
    ]

    assert features_1 != features_2

def test_build_synthetic_dataset_generates_many_unique_distances():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_synthetic_dataset(
        ego=ego,
        sample_count=100,
        seed=42
    )

    distances = {
        sample.features.distance
        for sample in dataset
        if sample.features.distance is not None
    }

    assert len(distances) >= 50

def test_build_synthetic_dataset_contains_all_traffic_geometries():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_synthetic_dataset(
        ego=ego,
        sample_count=100,
        seed=42
    )

    distances = [
        sample.features.distance
        for sample in dataset
    ]

    heading_differences = [
        sample.features.heading_difference
        for sample in dataset
        if sample.features.heading_difference is not None
    ]

    assert len(distances) == 100

    # Same-heading vehicles represent front/rear traffic.
    assert any(
        difference <= 45.0
        for difference in heading_differences
    )

    # Oncoming vehicles have a large heading difference.
    assert any(
        difference >= 135.0
        for difference in heading_differences
    )

    # Crossing vehicles have approximately perpendicular headings.
    assert any(
        67.5 <= difference <= 112.5
        for difference in heading_differences
    )

def test_build_synthetic_dataset_with_four_samples_covers_all_geometries():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_synthetic_dataset(
        ego=ego,
        sample_count=4,
        seed=123
    )

    heading_differences = [
        sample.features.heading_difference
        for sample in dataset
        if sample.features.heading_difference is not None
    ]

    assert len(heading_differences) == 4

    assert any(
        difference <= 45.0
        for difference in heading_differences
    )

    assert any(
        difference >= 135.0
        for difference in heading_differences
    )

    assert any(
        67.5 <= difference <= 112.5
        for difference in heading_differences
    )

from collections import Counter

from backend.risk.risk_engine import RiskLevel


def test_build_synthetic_dataset_contains_all_risk_classes():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_synthetic_dataset(
        ego=ego,
        sample_count=500,
        seed=42
    )

    class_counts = Counter(
        sample.label
        for sample in dataset
    )

    assert class_counts[RiskLevel.LOW] > 0
    assert class_counts[RiskLevel.MEDIUM] > 0
    assert class_counts[RiskLevel.HIGH] > 0
    assert class_counts[RiskLevel.CRITICAL] > 0
