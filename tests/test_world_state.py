from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState
from backend.world.world_state import WorldState


def test_world_state_stores_ego():

    ego = EgoVehicleState(
        speed=36.0,
        heading=90.0
    )

    world = WorldState(
        ego=ego
    )

    assert world.ego == ego
    assert world.vehicle_count() == 0


def test_world_state_adds_vehicle():

    ego = EgoVehicleState()

    world = WorldState(
        ego=ego
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    world.update_vehicle(vehicle)

    assert world.vehicle_count() == 1
    assert world.get_vehicle("V001") == vehicle


def test_world_state_updates_vehicle():

    ego = EgoVehicleState()

    world = WorldState(
        ego=ego
    )

    vehicle1 = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=50.0
    )

    vehicle2 = VehicleState(
        vehicle_id="V001",
        position=(20.0, 0.0),
        speed=55.0
    )

    world.update_vehicle(vehicle1)
    world.update_vehicle(vehicle2)

    assert world.vehicle_count() == 1

    vehicle = world.get_vehicle("V001")

    assert vehicle is not None
    assert vehicle.position == (20.0, 0.0)
    assert vehicle.speed == 55.0


def test_world_state_multiple_vehicles():

    world = WorldState(
        ego=EgoVehicleState()
    )

    for vehicle_id in [
        "V001",
        "V002",
        "V003"
    ]:

        world.update_vehicle(
            VehicleState(
                vehicle_id=vehicle_id,
                speed=40.0
            )
        )

    assert world.vehicle_count() == 3

    vehicles = world.get_all_vehicles()

    assert len(vehicles) == 3

    ids = {
        vehicle.vehicle_id
        for vehicle in vehicles
    }

    assert ids == {
        "V001",
        "V002",
        "V003"
    }


def test_world_state_remove_vehicle():

    world = WorldState(
        ego=EgoVehicleState()
    )

    world.update_vehicle(
        VehicleState(
            vehicle_id="V001"
        )
    )

    assert world.remove_vehicle("V001") is True

    assert world.vehicle_count() == 0

    assert world.get_vehicle("V001") is None


def test_world_state_remove_missing_vehicle():

    world = WorldState(
        ego=EgoVehicleState()
    )

    assert world.remove_vehicle("UNKNOWN") is False