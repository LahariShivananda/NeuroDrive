from backend.models.vehicle import VehicleState


def test_vehicle_creation():

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(25.0, 2.0),
        speed=50.0,
        heading=180.0
    )

    assert vehicle.vehicle_id == "V001"
    assert vehicle.position == (25.0, 2.0)
    assert vehicle.speed == 50.0
    assert vehicle.heading == 180.0


def test_vehicle_with_missing_data():

    vehicle = VehicleState(
        vehicle_id="V002",
        speed=40.0
    )

    assert vehicle.speed == 40.0
    assert vehicle.position is None
    assert vehicle.heading is None

    assert vehicle.is_speed_available()
    assert not vehicle.is_position_available()
    assert not vehicle.is_heading_available()