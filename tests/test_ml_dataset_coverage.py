from collections import Counter

from backend.models.ego import EgoVehicleState
from ml.dataset import build_balanced_synthetic_dataset


def test_balanced_dataset_has_reasonable_geometry_coverage():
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

    geometry_counts = Counter()

    for sample in dataset:
        vehicle_id = sample.vehicle_id

        # Geometry is encoded in the generated sample's
        # vehicle_id only indirectly, so inspect the
        # feature pattern instead.
        #
        # This diagnostic groups samples by their heading
        # difference and motion characteristics.

        features = sample.features

        if features.heading_difference is not None:
            heading_difference = features.heading_difference
        else:
            heading_difference = 0.0

        if heading_difference <= 45.0:
            geometry = "same_direction"
        elif heading_difference >= 135.0:
            geometry = "oncoming"
        elif 67.5 <= heading_difference <= 112.5:
            geometry = "crossing"
        else:
            geometry = "other"

        geometry_counts[
            (sample.label.value, geometry)
        ] += 1

    print("\nRisk × Geometry Coverage:")

    for key, count in sorted(geometry_counts.items()):
        print(f"{key}: {count}")

    assert len(dataset) == 400
    assert len(geometry_counts) >= 4