import pytest

from backend.models.vehicle import VehicleState
from backend.prediction.ttc import (
    calculate_time_to_collision,
    calculate_ttc,
)


def test_closing_vehicle_has_finite_ttc():
    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=(50.0, 0.0),
        velocity=(5.0, 0.0),
    )

    assert calculate_time_to_collision(ego, vehicle) == 10.0


def test_vehicle_moving_away_has_no_ttc():
    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=(50.0, 0.0),
        velocity=(15.0, 0.0),
    )

    assert calculate_time_to_collision(ego, vehicle) is None


def test_side_by_side_motion_has_no_ttc():
    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=(0.0, 10.0),
        velocity=(10.0, 0.0),
    )

    assert calculate_time_to_collision(ego, vehicle) is None


def test_already_collocated_vehicles_have_zero_ttc():
    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=(0.0, 0.0),
        velocity=(5.0, 0.0),
    )

    assert calculate_time_to_collision(ego, vehicle) == 0.0


def test_missing_position_returns_no_ttc():
    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=None,
        velocity=(5.0, 0.0),
    )

    assert calculate_time_to_collision(ego, vehicle) is None


def test_missing_velocity_returns_no_ttc():
    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=(50.0, 0.0),
        velocity=None,
    )

    assert calculate_time_to_collision(ego, vehicle) is None


def test_ttc_alias_matches_main_function():
    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
    )

    vehicle = VehicleState(
        vehicle_id="V1",
        position=(50.0, 0.0),
        velocity=(5.0, 0.0),
    )

    assert calculate_ttc(ego, vehicle) == calculate_time_to_collision(ego, vehicle)