import pytest

from backend.models.vehicle import VehicleState
from backend.prediction.trajectory import (
    predict_position,
    predict_position_with_acceleration,
    predict_trajectory,
    predict_trajectory_with_acceleration,
    calculate_closest_approach_with_acceleration_vector
)

from backend.prediction.trajectory import (
    calculate_closest_approach,
    calculate_stopping_time,
    calculate_stopping_distance,
    calculate_closest_approach_with_acceleration
)

def test_predict_position():

    state = VehicleState(
        vehicle_id="V001",
        position=(10.0, 5.0),
        speed=10.0,
        velocity=(10.0, 0.0)
    )

    predicted = predict_position(
        state,
        2.0
    )

    assert predicted == (30.0, 5.0)


def test_predict_position_with_y_velocity():

    state = VehicleState(
        vehicle_id="V002",
        position=(10.0, 5.0),
        speed=10.0,
        velocity=(0.0, 10.0)
    )

    predicted = predict_position(
        state,
        3.0
    )

    assert predicted == (10.0, 35.0)


def test_predict_position_missing_position():

    state = VehicleState(
        vehicle_id="V003",
        position=None,
        speed=10.0,
        velocity=(10.0, 0.0)
    )

    predicted = predict_position(
        state,
        2.0
    )

    assert predicted is None


def test_predict_position_missing_velocity():

    state = VehicleState(
        vehicle_id="V004",
        position=(10.0, 5.0),
        speed=10.0,
        velocity=None
    )

    predicted = predict_position(
        state,
        2.0
    )

    assert predicted is None


def test_negative_time_rejected():

    state = VehicleState(
        vehicle_id="V005",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    with pytest.raises(ValueError):
        predict_position(
            state,
            -1.0
        )


def test_predict_trajectory():

    state = VehicleState(
        vehicle_id="V006",
        position=(0.0, 0.0),
        speed=10.0,
        velocity=(10.0, 0.0)
    )

    trajectory = predict_trajectory(
        state,
        time_horizon=5.0,
        interval=1.0
    )

    assert len(trajectory) == 5

    assert trajectory[0].timestamp == 1.0
    assert trajectory[0].position == (10.0, 0.0)

    assert trajectory[4].timestamp == 5.0
    assert trajectory[4].position == (50.0, 0.0)


def test_invalid_trajectory_parameters():

    state = VehicleState(
        vehicle_id="V007",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    with pytest.raises(ValueError):
        predict_trajectory(
            state,
            time_horizon=0
        )

    with pytest.raises(ValueError):
        predict_trajectory(
            state,
            interval=0
        )

def test_predict_position_with_acceleration():

    state = VehicleState(
        vehicle_id="V008",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=2.0
    )

    predicted = predict_position_with_acceleration(
        state,
        3.0
    )

    # x = 0 + (10 × 3) + (0.5 × 2 × 3²)
    # x = 39
    assert predicted == (39.0, 0.0)


def test_predict_position_with_y_velocity_and_acceleration():

    state = VehicleState(
        vehicle_id="V009",
        position=(0.0, 0.0),
        velocity=(0.0, 10.0),
        acceleration=2.0
    )

    predicted = predict_position_with_acceleration(
        state,
        3.0
    )

    assert predicted == (0.0, 39.0)


def test_acceleration_prediction_without_acceleration():

    state = VehicleState(
        vehicle_id="V010",
        position=(10.0, 5.0),
        velocity=(10.0, 0.0),
        acceleration=None
    )

    predicted = predict_position_with_acceleration(
        state,
        2.0
    )

    assert predicted == (30.0, 5.0)


def test_acceleration_prediction_missing_position():

    state = VehicleState(
        vehicle_id="V011",
        position=None,
        velocity=(10.0, 0.0),
        acceleration=2.0
    )

    predicted = predict_position_with_acceleration(
        state,
        2.0
    )

    assert predicted is None


def test_acceleration_prediction_missing_velocity():

    state = VehicleState(
        vehicle_id="V012",
        position=(10.0, 5.0),
        velocity=None,
        acceleration=2.0
    )

    predicted = predict_position_with_acceleration(
        state,
        2.0
    )

    assert predicted is None


def test_predict_trajectory_with_acceleration():

    state = VehicleState(
        vehicle_id="V013",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=2.0
    )

    trajectory = predict_trajectory_with_acceleration(
        state,
        time_horizon=3.0,
        interval=1.0
    )

    assert len(trajectory) == 3

    assert trajectory[0].timestamp == 1.0
    assert trajectory[0].position == (11.0, 0.0)

    assert trajectory[1].timestamp == 2.0
    assert trajectory[1].position == (24.0, 0.0)

    assert trajectory[2].timestamp == 3.0
    assert trajectory[2].position == (39.0, 0.0)

def test_calculate_closest_approach_oncoming():

    state = VehicleState(
        vehicle_id="V001",
        position=(50.0, 0.0),
        velocity=(-20.0, 0.0)
    )

    result = calculate_closest_approach(
        state,
        time_horizon=5.0
    )

    assert result == (
        2.5,
        0.0
    )

def test_calculate_closest_approach_moving_away():

    state = VehicleState(
        vehicle_id="V002",
        position=(30.0, 0.0),
        velocity=(2.0, 0.0)
    )

    result = calculate_closest_approach(
        state,
        time_horizon=5.0
    )

    assert result == (
        0.0,
        30.0
    )

def test_calculate_closest_approach_crossing():

    state = VehicleState(
        vehicle_id="V003",
        position=(10.0, 10.0),
        velocity=(0.0, -10.0)
    )

    result = calculate_closest_approach(
        state,
        time_horizon=5.0
    )

    assert result == (
        1.0,
        10.0
    )

def test_calculate_closest_approach_stationary():

    state = VehicleState(
        vehicle_id="V004",
        position=(3.0, 4.0),
        velocity=(0.0, 0.0)
    )

    result = calculate_closest_approach(
        state,
        time_horizon=5.0
    )

    assert result == (
        0.0,
        5.0
    )

def test_calculate_closest_approach_missing_position():

    state = VehicleState(
        vehicle_id="V005",
        position=None,
        velocity=(10.0, 0.0)
    )

    result = calculate_closest_approach(
        state,
        time_horizon=5.0
    )

    assert result is None

def test_calculate_closest_approach_missing_velocity():

    state = VehicleState(
        vehicle_id="V006",
        position=(10.0, 0.0),
        velocity=None
    )

    result = calculate_closest_approach(
        state,
        time_horizon=5.0
    )

    assert result is None

def test_closest_approach_is_limited_by_horizon():

    state = VehicleState(
        vehicle_id="V007",
        position=(50.0, 0.0),
        velocity=(-5.0, 0.0)
    )

    result = calculate_closest_approach(
        state,
        time_horizon=5.0
    )

    assert result == (
        5.0,
        25.0
    )

def test_acceleration_prediction_vehicle_stops_when_braking():

    state = VehicleState(
        vehicle_id="BRAKE_001",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=-5.0
    )

    predicted = predict_position_with_acceleration(
        state,
        2.0
    )

    assert predicted == (
        10.0,
        0.0
    )

def test_acceleration_prediction_does_not_reverse_after_stop():

    state = VehicleState(
        vehicle_id="BRAKE_002",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=-5.0
    )

    predicted = predict_position_with_acceleration(
        state,
        3.0
    )

    assert predicted == (
        10.0,
        0.0
    )

def test_calculate_stopping_time():

    state = VehicleState(
        vehicle_id="STOP_001",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=-5.0
    )

    result = calculate_stopping_time(state)

    assert result == 2.0


def test_calculate_stopping_time_with_y_velocity():

    state = VehicleState(
        vehicle_id="STOP_002",
        position=(0.0, 0.0),
        velocity=(0.0, 20.0),
        acceleration=-4.0
    )

    result = calculate_stopping_time(state)

    assert result == 5.0


def test_calculate_stopping_time_stationary_vehicle():

    state = VehicleState(
        vehicle_id="STOP_003",
        position=(0.0, 0.0),
        velocity=(0.0, 0.0),
        acceleration=-5.0
    )

    result = calculate_stopping_time(state)

    assert result == 0.0


def test_calculate_stopping_time_unavailable():

    state = VehicleState(
        vehicle_id="STOP_004",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=None
    )

    result = calculate_stopping_time(state)

    assert result is None


def test_calculate_stopping_time_not_braking():

    state = VehicleState(
        vehicle_id="STOP_005",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=2.0
    )

    result = calculate_stopping_time(state)

    assert result is None

def test_calculate_stopping_distance():

    state = VehicleState(
        vehicle_id="DIST_001",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=-5.0
    )

    result = calculate_stopping_distance(state)

    assert result == 10.0


def test_calculate_stopping_distance_with_y_velocity():

    state = VehicleState(
        vehicle_id="DIST_002",
        position=(0.0, 0.0),
        velocity=(0.0, 20.0),
        acceleration=-4.0
    )

    result = calculate_stopping_distance(state)

    assert result == 50.0


def test_calculate_stopping_distance_stationary_vehicle():

    state = VehicleState(
        vehicle_id="DIST_003",
        position=(0.0, 0.0),
        velocity=(0.0, 0.0),
        acceleration=-5.0
    )

    result = calculate_stopping_distance(state)

    assert result == 0.0


def test_calculate_stopping_distance_unavailable():

    state = VehicleState(
        vehicle_id="DIST_004",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=None
    )

    result = calculate_stopping_distance(state)

    assert result is None


def test_calculate_stopping_distance_not_braking():

    state = VehicleState(
        vehicle_id="DIST_005",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=2.0
    )

    result = calculate_stopping_distance(state)

    assert result is None

def test_calculate_closest_approach_with_braking():

    state = VehicleState(
        vehicle_id="BRAKE_CA_001",
        position=(30.0, 0.0),
        velocity=(-10.0, 0.0),
        acceleration=-5.0
    )

    result = calculate_closest_approach_with_acceleration(
        state,
        time_horizon=5.0
    )

    assert result == (
        2.0,
        20.0
    )

def test_calculate_closest_approach_with_braking_and_lateral_offset():

    state = VehicleState(
        vehicle_id="BRAKE_CA_002",
        position=(30.0, 5.0),
        velocity=(-10.0, 0.0),
        acceleration=-5.0
    )

    result = calculate_closest_approach_with_acceleration(
        state,
        time_horizon=5.0
    )

    assert result == (
        2.0,
        20.616
    )

def test_calculate_closest_approach_with_acceleration_vector():

    result = calculate_closest_approach_with_acceleration_vector(
        position=(30.0, 0.0),
        velocity=(-10.0, 0.0),
        acceleration=(5.0, 0.0),
        time_horizon=5.0
    )

    assert result == (2.0, 20.0)


def test_calculate_closest_approach_with_acceleration_vector_lateral():

    result = calculate_closest_approach_with_acceleration_vector(
        position=(30.0, 5.0),
        velocity=(-10.0, 0.0),
        acceleration=(5.0, 0.0),
        time_horizon=5.0
    )

    assert result == (2.0, 20.616)


def test_calculate_closest_approach_with_acceleration_vector_zero_acceleration():

    result = calculate_closest_approach_with_acceleration_vector(
        position=(10.0, 5.0),
        velocity=(-8.0, 0.0),
        acceleration=(0.0, 0.0),
        time_horizon=5.0
    )

    assert result == (1.25, 5.0)