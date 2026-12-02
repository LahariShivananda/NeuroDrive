from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    DatasetSample,
    create_dataset_sample
)


def test_create_dataset_sample():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(50.0, 0.0),
        velocity=(5.0, 0.0),
        heading=0.0,
        confidence=0.9
    )

    sample = create_dataset_sample(
        ego=ego,
        vehicle=vehicle,
        label=RiskLevel.HIGH
    )

    assert isinstance(
        sample,
        DatasetSample
    )

    assert sample.vehicle_id == "V001"

    assert sample.label == RiskLevel.HIGH

    assert sample.features.distance == 50.0

    assert sample.features.relative_speed == 5.0

    assert sample.features.closing_speed == 5.0

    assert sample.features.ttc == 10.0

    assert sample.features.heading_difference == 0.0

    assert sample.features.confidence == 0.9