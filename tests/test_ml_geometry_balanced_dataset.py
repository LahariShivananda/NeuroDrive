from collections import Counter

from backend.models.ego import EgoVehicleState
from ml.dataset import build_balanced_geometry_dataset


def test_geometry_balanced_dataset():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    dataset = build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=10,
        seed=42
    )

    assert len(dataset) == 160

    coverage = Counter(
        (
            sample.geometry,
            sample.label.value
        )
        for sample in dataset
    )

    geometries = [
        "front",
        "rear",
        "oncoming",
        "crossing"
    ]

    risk_levels = [
        "LOW",
        "MEDIUM",
        "HIGH",
        "CRITICAL"
    ]

    for geometry in geometries:
        for risk_level in risk_levels:
            assert coverage[
                (geometry, risk_level)
            ] == 10


def test_geometry_balanced_dataset_has_equal_risk_counts():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    dataset = build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=10,
        seed=42
    )

    risk_counts = Counter(
        sample.label.value
        for sample in dataset
    )

    assert risk_counts == {
        "LOW": 40,
        "MEDIUM": 40,
        "HIGH": 40,
        "CRITICAL": 40,
    }