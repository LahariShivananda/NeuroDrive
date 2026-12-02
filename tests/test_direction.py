from backend.models.vehicle import VehicleState

from backend.perception.direction import (
    RelativePosition,
    MotionRelation,
    classify_relative_position,
    classify_motion
)


def test_front_position():

    result = classify_relative_position(
        (30.0, 0.0)
    )

    assert result == RelativePosition.FRONT


def test_rear_position():

    result = classify_relative_position(
        (-20.0, 0.0)
    )

    assert result == RelativePosition.REAR


def test_front_left_position():

    result = classify_relative_position(
        (30.0, 10.0)
    )

    assert result == RelativePosition.FRONT_LEFT


def test_front_right_position():

    result = classify_relative_position(
        (30.0, -10.0)
    )

    assert result == RelativePosition.FRONT_RIGHT


def test_unknown_position():

    result = classify_relative_position(None)

    assert result == RelativePosition.UNKNOWN


def test_approaching_vehicle():

    previous = VehicleState(
        vehicle_id="V001",
        position=(40.0, 0.0),
        speed=50.0
    )

    current = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    result = classify_motion(
        current,
        previous
    )

    assert result == MotionRelation.APPROACHING


def test_moving_away_vehicle():

    previous = VehicleState(
        vehicle_id="V002",
        position=(20.0, 0.0),
        speed=50.0
    )

    current = VehicleState(
        vehicle_id="V002",
        position=(30.0, 0.0),
        speed=50.0
    )

    result = classify_motion(
        current,
        previous
    )

    assert result == MotionRelation.MOVING_AWAY


def test_stationary_vehicle():

    current = VehicleState(
        vehicle_id="V003",
        position=(20.0, 0.0),
        speed=0.0
    )

    result = classify_motion(
        current,
        None
    )

    assert result == MotionRelation.STATIONARY


def test_oncoming_vehicle():

    current = VehicleState(
        vehicle_id="V004",
        position=(30.0, 0.0),
        speed=60.0,
        heading=180.0
    )

    result = classify_motion(
        current,
        None
    )

    assert result == MotionRelation.ONCOMING


def test_same_direction_vehicle():

    current = VehicleState(
        vehicle_id="V005",
        position=(30.0, 0.0),
        speed=60.0,
        heading=0.0
    )

    result = classify_motion(
        current,
        None
    )

    assert result == MotionRelation.SAME_DIRECTION

def test_same_direction_with_different_ego_heading():

    current = VehicleState(
        vehicle_id="V006",
        position=(30.0, 0.0),
        speed=60.0,
        heading=90.0
    )

    result = classify_motion(
        current,
        None,
        ego_heading=90.0
    )

    assert result == MotionRelation.SAME_DIRECTION


def test_oncoming_with_different_ego_heading():

    current = VehicleState(
        vehicle_id="V007",
        position=(30.0, 0.0),
        speed=60.0,
        heading=270.0
    )

    result = classify_motion(
        current,
        None,
        ego_heading=90.0
    )

    assert result == MotionRelation.ONCOMING


def test_crossing_vehicle_from_heading():

    current = VehicleState(
        vehicle_id="V008",
        position=(20.0, 20.0),
        speed=40.0,
        heading=90.0
    )

    result = classify_motion(
        current,
        None,
        ego_heading=0.0
    )

    assert result == MotionRelation.CROSSING


def test_heading_wraparound_same_direction():

    current = VehicleState(
        vehicle_id="V009",
        position=(30.0, 0.0),
        speed=40.0,
        heading=350.0
    )

    result = classify_motion(
        current,
        None,
        ego_heading=10.0
    )

    assert result == MotionRelation.SAME_DIRECTION


def test_approaching_takes_priority_over_heading():

    previous = VehicleState(
        vehicle_id="V010",
        position=(50.0, 0.0),
        speed=50.0,
        heading=0.0
    )

    current = VehicleState(
        vehicle_id="V010",
        position=(30.0, 0.0),
        speed=50.0,
        heading=0.0
    )

    result = classify_motion(
        current,
        previous,
        ego_heading=0.0
    )

    assert result == MotionRelation.APPROACHING