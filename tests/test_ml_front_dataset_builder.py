from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import build_front_dataset


def test_build_front_dataset():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dataset = build_front_dataset(
        ego=ego,
        distances=[2.0, 4.0, 8.0, 30.0],
        speeds=[10.0],
        accelerations=[0.0]
    )

    assert len(dataset) == 4

    labels = [sample.label for sample in dataset]

    assert labels == [
        RiskLevel.CRITICAL,
        RiskLevel.HIGH,
        RiskLevel.MEDIUM,
        RiskLevel.LOW
    ]