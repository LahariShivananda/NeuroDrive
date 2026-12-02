from datetime import datetime

from backend.models.messages import VehicleMessage
from backend.tracking.vehicle_tracker import VehicleTracker


def test_tracker_processes_complete_message():

    tracker = VehicleTracker()

    message = VehicleMessage(
        vehicle_id="V001",
        speed=50.0,
        range=30.0,
        angle=0.0,
        heading=0.0,
        acceleration=1.0,
        timestamp=datetime.now()
    )

    state = tracker.process_message(message)

    assert state is not None

    assert state.vehicle_id == "V001"
    assert state.speed == 50.0

    # Vehicle is directly ahead
    assert state.position == (30.0, 0.0)

    assert state.velocity == (13.889, 0.0)


def test_tracker_handles_angle():

    tracker = VehicleTracker()

    message = VehicleMessage(
        vehicle_id="V002",
        speed=40.0,
        range=20.0,
        angle=90.0
    )

    state = tracker.process_message(message)

    assert state is not None

    # 90 degrees means approximately sideways
    assert abs(state.position[0]) < 0.001
    assert abs(state.position[1] - 20.0) < 0.001


def test_tracker_handles_missing_data():

    tracker = VehicleTracker()

    message = VehicleMessage(
        vehicle_id="V003",
        speed=45.0
    )

    state = tracker.process_message(message)

    assert state is not None

    assert state.speed == 45.0

    # Cannot calculate position without range + angle
    assert state.position is None

    # Cannot calculate velocity vector without heading
    assert state.velocity is None


def test_tracker_rejects_invalid_message():

    tracker = VehicleTracker()

    message = VehicleMessage(
        vehicle_id="V004",
        speed=-10.0
    )

    state = tracker.process_message(message)

    assert state is None


def test_tracker_updates_vehicle():

    tracker = VehicleTracker()

    message1 = VehicleMessage(
        vehicle_id="V005",
        speed=40.0,
        range=50.0,
        angle=0.0
    )

    message2 = VehicleMessage(
        vehicle_id="V005",
        speed=45.0,
        range=40.0,
        angle=0.0
    )

    tracker.process_message(message1)
    tracker.process_message(message2)

    state = tracker.get_state("V005")

    assert state is not None
    assert state.speed == 45.0
    assert state.position == (40.0, 0.0)

def test_tracker_converts_kmh_to_ms():

    tracker = VehicleTracker()

    message = VehicleMessage(
        vehicle_id="V006",
        speed=36.0,
        heading=0.0
    )

    state = tracker.process_message(message)

    assert state is not None

    # 36 km/h = 10 m/s
    assert state.velocity == (10.0, 0.0)

def test_velocity_uses_ego_heading():

    message = VehicleMessage(
        vehicle_id="V006",
        speed=36.0,
        heading=90.0
    )

    tracker = VehicleTracker()

    state = tracker.process_message(
        message,
        ego_heading=90.0
    )

    assert state is not None

    assert state.velocity == (
        10.0,
        0.0
    )


def test_oncoming_velocity_in_ego_frame():

    message = VehicleMessage(
        vehicle_id="V007",
        speed=36.0,
        heading=270.0
    )

    tracker = VehicleTracker()

    state = tracker.process_message(
        message,
        ego_heading=90.0
    )

    assert state is not None

    assert state.velocity == (
        -10.0,
        0.0
    )


def test_perpendicular_velocity_in_ego_frame():

    message = VehicleMessage(
        vehicle_id="V008",
        speed=36.0,
        heading=180.0
    )

    tracker = VehicleTracker()

    state = tracker.process_message(
        message,
        ego_heading=90.0
    )

    assert state is not None

    assert state.velocity == (
        0.0,
        10.0
    )

def test_tracker_confidence_for_complete_message():

    message = VehicleMessage(
        vehicle_id="CONF_001",
        speed=36.0,
        range=20.0,
        angle=0.0,
        heading=0.0,
        acceleration=2.0,
        data_quality=1.0
    )

    tracker = VehicleTracker()

    state = tracker.process_message(message)

    assert state is not None
    assert state.confidence == 1.0


def test_tracker_confidence_for_partial_message():

    message = VehicleMessage(
        vehicle_id="CONF_002",
        speed=36.0,
        heading=0.0,
        data_quality=1.0
    )

    tracker = VehicleTracker()

    state = tracker.process_message(message)

    assert state is not None

    # 2 of 5 tracked fields are available.
    assert state.confidence == 0.4


def test_tracker_confidence_is_scaled_by_data_quality():

    message = VehicleMessage(
        vehicle_id="CONF_003",
        speed=36.0,
        range=20.0,
        angle=0.0,
        heading=0.0,
        acceleration=2.0,
        data_quality=0.6
    )

    tracker = VehicleTracker()

    state = tracker.process_message(message)

    assert state is not None
    assert state.confidence == 0.6


def test_tracker_zero_data_quality_produces_zero_confidence():

    message = VehicleMessage(
        vehicle_id="CONF_004",
        speed=36.0,
        range=20.0,
        angle=0.0,
        heading=0.0,
        acceleration=2.0,
        data_quality=0.0
    )

    tracker = VehicleTracker()

    state = tracker.process_message(message)

    assert state is not None
    assert state.confidence == 0.0