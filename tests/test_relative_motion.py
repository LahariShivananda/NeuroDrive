from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.perception.relative_motion import (
    calculate_relative_motion
)


def test_same_direction_vehicle():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        velocity=(12.0, 0.0)
    )

    result = calculate_relative_motion(
        ego,
        vehicle
    )

    assert result.relative_position == (
        30.0,
        0.0
    )

    assert result.relative_velocity == (
        2.0,
        0.0
    )


def test_oncoming_vehicle():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        velocity=(-10.0, 0.0)
    )

    result = calculate_relative_motion(
        ego,
        vehicle
    )

    assert result.relative_velocity == (
        -20.0,
        0.0
    )

    assert result.closing_speed == 20.0


def test_vehicle_moving_away():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        velocity=(15.0, 0.0)
    )

    result = calculate_relative_motion(
        ego,
        vehicle
    )

    assert result.closing_speed == -5.0


def test_crossing_vehicle():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(20.0, 20.0),
        velocity=(0.0, -10.0)
    )

    result = calculate_relative_motion(
        ego,
        vehicle
    )

    assert result.relative_position == (
        20.0,
        20.0
    )

    assert result.relative_velocity == (
        -10.0,
        -10.0
    )


def test_missing_position():

    ego = EgoVehicleState()

    vehicle = VehicleState(
        vehicle_id="V001",
        position=None,
        velocity=(10.0, 0.0)
    )

    result = calculate_relative_motion(
        ego,
        vehicle
    )

    assert result.relative_position is None
    assert result.relative_velocity is None
    assert result.closing_speed is None

def test_missing_velocity():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V006",
        position=(30.0, 0.0),
        velocity=None
    )

    result = calculate_relative_motion(
        ego,
        vehicle
    )

    assert result.relative_position == (
        30.0,
        0.0
    )

    assert result.relative_velocity is None
    assert result.relative_speed is None
    assert result.closing_speed is None