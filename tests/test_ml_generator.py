from backend.models.ego import EgoVehicleState
from ml.dataset import (
    generate_vehicle_state,
    generate_front_vehicle,
    generate_rear_vehicle,
    generate_oncoming_vehicle,
    generate_crossing_vehicle
)


def test_generate_vehicle_state_creates_expected_state():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    vehicle = generate_vehicle_state(
        vehicle_id="V1",
        position=(20.0, 0.0),
        velocity=(5.0, 0.0),
        acceleration=0.0,
        heading=0.0
    )

    assert vehicle.vehicle_id == "V1"
    assert vehicle.position == (20.0, 0.0)
    assert vehicle.velocity == (5.0, 0.0)
    assert vehicle.acceleration == 0.0
    assert vehicle.heading == 0.0

def test_generate_front_vehicle():
    vehicle = generate_vehicle_state(
        vehicle_id="V2",
        position=(30.0, 0.0),
        velocity=(5.0, 0.0),
        acceleration=0.0,
        heading=0.0
    )

    assert vehicle.position == (30.0, 0.0)
    assert vehicle.velocity == (5.0, 0.0)
    assert vehicle.heading == 0.0

def test_generate_front_vehicle_from_parameters():
    vehicle = generate_front_vehicle(
        vehicle_id="V3",
        distance=25.0,
        speed=8.0,
        acceleration=-1.0
    )

    assert vehicle.vehicle_id == "V3"
    assert vehicle.position == (25.0, 0.0)
    assert vehicle.velocity == (8.0, 0.0)
    assert vehicle.acceleration == -1.0
    assert vehicle.heading == 0.0

def test_generate_rear_vehicle():
    vehicle = generate_rear_vehicle(
        vehicle_id="V4",
        distance=20.0,
        speed=12.0,
        acceleration=1.0
    )

    assert vehicle.vehicle_id == "V4"
    assert vehicle.position == (-20.0, 0.0)
    assert vehicle.velocity == (12.0, 0.0)
    assert vehicle.acceleration == 1.0
    assert vehicle.heading == 0.0

def test_generate_oncoming_vehicle():
    vehicle = generate_oncoming_vehicle(
        vehicle_id="V5",
        distance=40.0,
        speed=10.0,
        acceleration=0.0
    )

    assert vehicle.vehicle_id == "V5"
    assert vehicle.position == (40.0, 0.0)
    assert vehicle.velocity == (-10.0, 0.0)
    assert vehicle.acceleration == 0.0
    assert vehicle.heading == 180.0

def test_generate_crossing_vehicle():
    vehicle = generate_crossing_vehicle(
        vehicle_id="V6",
        x_distance=20.0,
        y_distance=20.0,
        speed=10.0,
        acceleration=0.0
    )

    assert vehicle.vehicle_id == "V6"
    assert vehicle.position == (20.0, 20.0)
    assert vehicle.velocity == (0.0, -10.0)
    assert vehicle.acceleration == 0.0
    assert vehicle.heading == 270.0