import pytest

from backend.models.messages import VehicleMessage


def test_complete_vehicle_message():

    message = VehicleMessage(
        vehicle_id="V001",
        speed=60.0,
        acceleration=-2.0,
        range=30.0,
        angle=-15.0,
        heading=180.0,
        signal_strength=-65.0
    )

    assert message.vehicle_id == "V001"
    assert message.speed == 60.0
    assert message.range == 30.0
    assert message.angle == -15.0
    assert message.heading == 180.0

    assert message.has_speed()
    assert message.has_range()
    assert message.has_angle()
    assert message.has_acceleration()
    assert message.has_heading()

    assert message.is_valid()


def test_incomplete_vehicle_message():

    message = VehicleMessage(
        vehicle_id="V002",
        speed=45.0
    )

    assert message.has_speed()
    assert not message.has_range()
    assert not message.has_angle()
    assert not message.has_acceleration()
    assert not message.has_heading()

    assert message.is_valid()


def test_invalid_speed():

    message = VehicleMessage(
        vehicle_id="V003",
        speed=-20.0
    )

    assert not message.is_valid()


def test_invalid_range():

    message = VehicleMessage(
        vehicle_id="V004",
        range=-5.0
    )

    assert not message.is_valid()


def test_invalid_angle():

    message = VehicleMessage(
        vehicle_id="V005",
        angle=250.0
    )

    assert not message.is_valid()


def test_invalid_heading():

    message = VehicleMessage(
        vehicle_id="V006",
        heading=400.0
    )

    assert not message.is_valid()


def test_invalid_acceleration():

    message = VehicleMessage(
        vehicle_id="V007",
        acceleration=50.0
    )

    assert not message.is_valid()


def test_invalid_signal_strength():

    message = VehicleMessage(
        vehicle_id="V008",
        signal_strength=10.0
    )

    assert not message.is_valid()


def test_invalid_data_quality():

    message = VehicleMessage(
        vehicle_id="V009",
        data_quality=1.5
    )

    assert not message.is_valid()


def test_heading_normalization():

    message = VehicleMessage(
        vehicle_id="V010",
        heading=370.0
    )

    # The message itself is invalid because 370°
    # is outside the accepted input range.
    assert not message.is_valid()


def test_heading_normalization_negative():

    message = VehicleMessage(
        vehicle_id="V011",
        heading=350.0
    )

    assert message.normalized_heading() == 350.0


def test_zero_values_are_valid():

    message = VehicleMessage(
        vehicle_id="V012",
        speed=0.0,
        acceleration=0.0,
        range=0.0,
        angle=0.0,
        heading=0.0,
        data_quality=0.0
    )

    assert message.is_valid()

def test_heading_360_degrees_is_invalid():

    message = VehicleMessage(
        vehicle_id="V013",
        heading=360.0
    )

    assert not message.is_valid()


def test_heading_359_999_degrees_is_valid():

    message = VehicleMessage(
        vehicle_id="V014",
        heading=359.999
    )

    assert message.is_valid()

    assert message.normalized_heading() == 359.999