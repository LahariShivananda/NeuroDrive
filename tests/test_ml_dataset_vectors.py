from backend.models.ego import EgoVehicleState

from ml.dataset import (
    generate_front_vehicle,
    generate_labelled_sample
)
from ml.features import to_feature_vector


def test_dataset_sample_can_be_converted_to_feature_vector():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = generate_front_vehicle(
        vehicle_id="V1",
        distance=20.0,
        speed=5.0
    )

    sample = generate_labelled_sample(
        ego=ego,
        vehicle=vehicle
    )

    vector = to_feature_vector(sample.features)

    assert len(vector) == 8
    assert vector[0] == 20.0
    assert vector[1] == 5.0
    assert vector[2] == 5.0
    assert vector[3] == 4.0
    assert vector[4] == 0.0
    assert vector[5] == 0.0
    assert vector[6] == 4.0
    assert vector[7] == 1.0