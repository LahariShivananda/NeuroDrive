from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    calculate_dataset_label
)


def test_calculate_dataset_label_returns_critical():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(2.0, 0.0),
        velocity=(10.0, 0.0)
    )

    label = calculate_dataset_label(
        ego=ego,
        vehicle=vehicle
    )

    assert label == RiskLevel.CRITICAL


def test_calculate_dataset_label_returns_high():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V002",
        position=(4.0, 0.0),
        velocity=(10.0, 0.0)
    )

    label = calculate_dataset_label(
        ego=ego,
        vehicle=vehicle
    )

    assert label == RiskLevel.HIGH


def test_calculate_dataset_label_returns_medium():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V003",
        position=(8.0, 0.0),
        velocity=(10.0, 0.0)
    )

    label = calculate_dataset_label(
        ego=ego,
        vehicle=vehicle
    )

    assert label == RiskLevel.MEDIUM


def test_calculate_dataset_label_returns_low():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V004",
        position=(15.0, 0.0),
        velocity=(10.0, 0.0)
    )

    label = calculate_dataset_label(
        ego=ego,
        vehicle=vehicle
    )

    assert label == RiskLevel.LOW