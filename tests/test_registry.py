from datetime import datetime, timedelta

from backend.models.messages import VehicleMessage
from backend.models.vehicle import VehicleState
from backend.tracking.vehicle_registry import VehicleRegistry


def create_state(
    vehicle_id: str
) -> VehicleState:

    return VehicleState(
        vehicle_id=vehicle_id,
        position=(10.0, 0.0),
        speed=50.0,
        heading=0.0,
        velocity=(50.0, 0.0)
    )


def test_add_vehicle():

    registry = VehicleRegistry()

    message = VehicleMessage(
        vehicle_id="V001",
        speed=50.0
    )

    state = create_state("V001")

    assert registry.update(
        message,
        state
    )

    assert registry.count() == 1

    assert registry.get(
        "V001"
    ) == state


def test_update_existing_vehicle():

    registry = VehicleRegistry()

    message1 = VehicleMessage(
        vehicle_id="V001",
        speed=50.0
    )

    state1 = create_state("V001")

    registry.update(
        message1,
        state1
    )

    state2 = VehicleState(
        vehicle_id="V001",
        position=(20.0, 0.0),
        speed=60.0,
        heading=0.0,
        velocity=(60.0, 0.0)
    )

    message2 = VehicleMessage(
        vehicle_id="V001",
        speed=60.0
    )

    registry.update(
        message2,
        state2
    )

    assert registry.count() == 1

    assert registry.get(
        "V001"
    ) == state2


def test_multiple_vehicles():

    registry = VehicleRegistry()

    for vehicle_id in [
        "V001",
        "V002",
        "V003"
    ]:

        message = VehicleMessage(
            vehicle_id=vehicle_id,
            speed=40.0
        )

        state = create_state(
            vehicle_id
        )

        registry.update(
            message,
            state
        )

    assert registry.count() == 3

    vehicles = registry.get_all()

    ids = {
        vehicle.vehicle_id
        for vehicle in vehicles
    }

    assert ids == {
        "V001",
        "V002",
        "V003"
    }


def test_invalid_message_rejected():

    registry = VehicleRegistry()

    message = VehicleMessage(
        vehicle_id="V001",
        speed=-10.0
    )

    state = create_state("V001")

    assert not registry.update(
        message,
        state
    )

    assert registry.count() == 0


def test_mismatched_vehicle_ids_rejected():

    registry = VehicleRegistry()

    message = VehicleMessage(
        vehicle_id="V001",
        speed=50.0
    )

    state = create_state("V002")

    assert not registry.update(
        message,
        state
    )

    assert registry.count() == 0


def test_remove_vehicle():

    registry = VehicleRegistry()

    message = VehicleMessage(
        vehicle_id="V001",
        speed=50.0
    )

    state = create_state("V001")

    registry.update(
        message,
        state
    )

    assert registry.remove(
        "V001"
    )

    assert registry.count() == 0

    assert registry.get(
        "V001"
    ) is None


def test_remove_stale_vehicle():

    base_time = datetime.now()

    registry = VehicleRegistry(
        stale_timeout=3.0
    )

    message = VehicleMessage(
        vehicle_id="V001",
        speed=50.0,
        timestamp=base_time
    )

    state = create_state("V001")

    registry.update(
        message,
        state
    )

    future_time = (
        base_time +
        timedelta(seconds=5)
    )

    removed = registry.remove_stale(
        future_time
    )

    assert removed == ["V001"]

    assert registry.count() == 0


def test_recent_vehicle_not_removed():

    base_time = datetime.now()

    registry = VehicleRegistry(
        stale_timeout=3.0
    )

    message = VehicleMessage(
        vehicle_id="V001",
        speed=50.0,
        timestamp=base_time
    )

    state = create_state("V001")

    registry.update(
        message,
        state
    )

    future_time = (
        base_time +
        timedelta(seconds=2)
    )

    removed = registry.remove_stale(
        future_time
    )

    assert removed == []

    assert registry.count() == 1


def test_last_seen():

    timestamp = datetime.now()

    registry = VehicleRegistry()

    message = VehicleMessage(
        vehicle_id="V001",
        speed=50.0,
        timestamp=timestamp
    )

    state = create_state("V001")

    registry.update(
        message,
        state
    )

    assert registry.last_seen(
        "V001"
    ) == timestamp

def test_vehicle_at_exact_stale_timeout_is_not_removed():

    base_time = datetime.now()

    registry = VehicleRegistry(
        stale_timeout=3.0
    )

    message = VehicleMessage(
        vehicle_id="V006",
        speed=50.0,
        timestamp=base_time
    )

    state = create_state("V006")

    registry.update(
        message,
        state
    )

    exact_timeout = (
        base_time +
        timedelta(seconds=3)
    )

    removed = registry.remove_stale(
        exact_timeout
    )

    assert removed == []
    assert registry.count() == 1

def test_older_message_cannot_overwrite_newer_vehicle_state():

    base_time = datetime.now()

    registry = VehicleRegistry()

    newer_message = VehicleMessage(
        vehicle_id="V007",
        speed=60.0,
        timestamp=base_time + timedelta(seconds=2)
    )

    newer_state = VehicleState(
        vehicle_id="V007",
        position=(20.0, 0.0),
        speed=60.0,
        heading=0.0,
        velocity=(60.0, 0.0)
    )

    older_message = VehicleMessage(
        vehicle_id="V007",
        speed=40.0,
        timestamp=base_time
    )

    older_state = VehicleState(
        vehicle_id="V007",
        position=(40.0, 0.0),
        speed=40.0,
        heading=0.0,
        velocity=(40.0, 0.0)
    )

    assert registry.update(
        newer_message,
        newer_state
    ) is True

    assert registry.update(
        older_message,
        older_state
    ) is False

    assert registry.get("V007") == newer_state

    assert registry.last_seen("V007") == (
        base_time + timedelta(seconds=2)
    )


def test_same_timestamp_message_can_update_existing_state():

    timestamp = datetime.now()

    registry = VehicleRegistry()

    message1 = VehicleMessage(
        vehicle_id="V008",
        speed=50.0,
        timestamp=timestamp
    )

    state1 = VehicleState(
        vehicle_id="V008",
        position=(30.0, 0.0),
        speed=50.0,
        heading=0.0,
        velocity=(50.0, 0.0)
    )

    message2 = VehicleMessage(
        vehicle_id="V008",
        speed=70.0,
        timestamp=timestamp
    )

    state2 = VehicleState(
        vehicle_id="V008",
        position=(15.0, 0.0),
        speed=70.0,
        heading=0.0,
        velocity=(70.0, 0.0)
    )

    assert registry.update(
        message1,
        state1
    ) is True

    assert registry.update(
        message2,
        state2
    ) is True

    assert registry.get("V008") == state2
    assert registry.last_seen("V008") == timestamp