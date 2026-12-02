from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import generate_labelled_front_dataset


def test_generate_labelled_front_dataset():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    configurations = [
        (30.0, 10.0, 0.0),
        (8.0, 10.0, 0.0),
        (4.0, 10.0, 0.0),
        (2.0, 10.0, 0.0),
    ]

    dataset = generate_labelled_front_dataset(
        ego=ego,
        configurations=configurations
    )

    assert len(dataset) == 4

    assert dataset[0].label == RiskLevel.LOW
    assert dataset[1].label == RiskLevel.MEDIUM
    assert dataset[2].label == RiskLevel.HIGH
    assert dataset[3].label == RiskLevel.CRITICAL