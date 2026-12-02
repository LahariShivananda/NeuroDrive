from backend.world.world_model import WorldModel
from backend.models.vehicle import VehicleState


def test_add_vehicle():

    world = WorldModel()

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    world.update_vehicle(vehicle)

    assert world.vehicle_count() == 1
    assert world.get_vehicle("V001") == vehicle


def test_multiple_vehicles():

    world = WorldModel()

    vehicle1 = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    vehicle2 = VehicleState(
        vehicle_id="V002",
        position=(-20.0, 0.0),
        speed=40.0
    )

    vehicle3 = VehicleState(
        vehicle_id="V003",
        position=(10.0, 15.0),
        speed=30.0
    )

    world.update_vehicle(vehicle1)
    world.update_vehicle(vehicle2)
    world.update_vehicle(vehicle3)

    assert world.vehicle_count() == 3

    vehicles = world.get_all_vehicles()

    assert len(vehicles) == 3


def test_vehicle_history():

    world = WorldModel()

    state1 = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    state2 = VehicleState(
        vehicle_id="V001",
        position=(25.0, 0.0),
        speed=52.0
    )

    world.update_vehicle(state1)
    world.update_vehicle(state2)

    history = world.get_vehicle_history("V001")

    assert len(history) == 1
    assert history[0].position == (30.0, 0.0)

    current = world.get_vehicle("V001")

    assert current.position == (25.0, 0.0)


def test_remove_vehicle():

    world = WorldModel()

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0)
    )

    world.update_vehicle(vehicle)

    assert world.vehicle_count() == 1

    world.remove_vehicle("V001")

    assert world.vehicle_count() == 0

    # History should still exist
    assert len(world.get_vehicle_history("V001")) == 0

def test_history_is_preserved_after_vehicle_removal():

    world = WorldModel()

    state1 = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    state2 = VehicleState(
        vehicle_id="V001",
        position=(25.0, 0.0),
        speed=52.0
    )

    world.update_vehicle(state1)
    world.update_vehicle(state2)

    world.remove_vehicle("V001")

    assert world.get_vehicle("V001") is None

    history = world.get_vehicle_history("V001")

    assert len(history) == 1
    assert history[0] == state1


def test_vehicle_history_cannot_be_modified_externally():

    world = WorldModel()

    state1 = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    state2 = VehicleState(
        vehicle_id="V001",
        position=(25.0, 0.0),
        speed=52.0
    )

    world.update_vehicle(state1)
    world.update_vehicle(state2)

    history = world.get_vehicle_history("V001")

    history.clear()

    preserved_history = world.get_vehicle_history("V001")

    assert len(preserved_history) == 1
    assert preserved_history[0] == state1