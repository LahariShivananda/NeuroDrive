from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.perception.direction import (
    MotionRelation,
    RelativePosition
)

from backend.perception.heading import HeadingRelation

from backend.perception.situation import (
    assess_vehicle_situation
)


def test_front_same_direction_vehicle():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        velocity=(12.0, 0.0),
        speed=43.2,
        heading=0.0
    )

    situation = assess_vehicle_situation(
        ego,
        vehicle
    )

    assert situation.vehicle_id == "V001"

    assert situation.relative_position == (
        RelativePosition.FRONT
    )

    assert situation.heading_relation == (
        HeadingRelation.SAME_DIRECTION
    )

    assert situation.motion_relation == (
        MotionRelation.SAME_DIRECTION
    )

    assert situation.relative_position_xy == (
        30.0,
        0.0
    )


def test_front_oncoming_vehicle():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=90.0
    )

    vehicle = VehicleState(
        vehicle_id="V002",
        position=(30.0, 0.0),
        velocity=(-10.0, 0.0),
        speed=36.0,
        heading=270.0
    )

    situation = assess_vehicle_situation(
        ego,
        vehicle
    )

    assert situation.relative_position == (
        RelativePosition.FRONT
    )

    assert situation.heading_relation == (
        HeadingRelation.ONCOMING
    )

    assert situation.heading_difference == 180.0

    assert situation.motion_relation == (
        MotionRelation.ONCOMING
    )


def test_crossing_vehicle():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = VehicleState(
        vehicle_id="V003",
        position=(20.0, 20.0),
        velocity=(0.0, -10.0),
        speed=36.0,
        heading=90.0
    )

    situation = assess_vehicle_situation(
        ego,
        vehicle
    )

    assert situation.relative_position == (
        RelativePosition.FRONT_LEFT
    )

    assert situation.heading_relation == (
        HeadingRelation.PERPENDICULAR
    )

    assert situation.motion_relation == (
        MotionRelation.CROSSING
    )


def test_approaching_vehicle():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    previous = VehicleState(
        vehicle_id="V004",
        position=(40.0, 0.0),
        velocity=(5.0, 0.0),
        speed=18.0,
        heading=0.0
    )

    current = VehicleState(
        vehicle_id="V004",
        position=(30.0, 0.0),
        velocity=(5.0, 0.0),
        speed=18.0,
        heading=0.0
    )

    situation = assess_vehicle_situation(
        ego,
        current,
        previous
    )

    assert situation.relative_position == (
        RelativePosition.FRONT
    )

    assert situation.motion_relation == (
        MotionRelation.APPROACHING
    )

    assert situation.closing_speed == 5.0


def test_missing_position():

    ego = EgoVehicleState(
        heading=0.0
    )

    vehicle = VehicleState(
        vehicle_id="V005",
        position=None,
        speed=20.0,
        heading=0.0
    )

    situation = assess_vehicle_situation(
        ego,
        vehicle
    )

    assert situation.relative_position == (
        RelativePosition.UNKNOWN
    )

    assert situation.relative_position_xy is None

