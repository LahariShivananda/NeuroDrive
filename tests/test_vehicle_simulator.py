import pytest

from simulation.vehicle_simulator import (
    SimulatedVehicle,
    VehicleSimulator
)

from backend.prediction.trajectory import (
    predict_position_with_acceleration
)

from datetime import datetime


def test_simulated_vehicle_to_vehicle_state():

    vehicle = SimulatedVehicle(
        vehicle_id="V001",
        position=(30.0, 5.0),
        velocity=(10.0, 0.0),
        acceleration=2.0,
        heading=0.0,
        confidence=0.9
    )

    state = vehicle.to_vehicle_state()

    assert state.vehicle_id == "V001"
    assert state.position == (30.0, 5.0)
    assert state.velocity == (10.0, 0.0)
    assert state.speed == 36.0
    assert state.acceleration == 2.0
    assert state.heading == 0.0
    assert state.confidence == 0.9


def test_simulator_constant_velocity():

    vehicle = SimulatedVehicle(
        vehicle_id="V002",
        position=(30.0, 0.0),
        velocity=(10.0, 0.0)
    )

    simulator = VehicleSimulator(vehicle)

    state = simulator.step(2.0)

    assert state.position == (50.0, 0.0)
    assert state.velocity == (10.0, 0.0)
    assert state.speed == 36.0


def test_simulator_constant_acceleration():

    vehicle = SimulatedVehicle(
        vehicle_id="V003",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=2.0
    )

    simulator = VehicleSimulator(vehicle)

    state = simulator.step(3.0)

    assert state.position == (39.0, 0.0)
    assert state.velocity == (16.0, 0.0)
    assert state.speed == 57.6


def test_simulator_y_direction():

    vehicle = SimulatedVehicle(
        vehicle_id="V004",
        position=(0.0, 10.0),
        velocity=(0.0, 5.0)
    )

    simulator = VehicleSimulator(vehicle)

    state = simulator.step(2.0)

    assert state.position == (0.0, 20.0)
    assert state.velocity == (0.0, 5.0)
    assert state.speed == 18.0


def test_simulator_negative_time_rejected():

    vehicle = SimulatedVehicle(
        vehicle_id="V005",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    simulator = VehicleSimulator(vehicle)

    with pytest.raises(ValueError):
        simulator.step(-1.0)

def test_simulator_vehicle_stops_when_braking():

    vehicle = SimulatedVehicle(
        vehicle_id="BRAKE_001",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=-5.0
    )

    simulator = VehicleSimulator(vehicle)

    state = simulator.step(2.0)

    assert state.position == (10.0, 0.0)
    assert state.velocity == (0.0, 0.0)
    assert state.speed == 0.0


def test_simulator_does_not_reverse_after_stop():

    vehicle = SimulatedVehicle(
        vehicle_id="BRAKE_002",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=-5.0
    )

    simulator = VehicleSimulator(vehicle)

    state = simulator.step(3.0)

    assert state.position == (10.0, 0.0)
    assert state.velocity == (0.0, 0.0)
    assert state.speed == 0.0

def test_simulator_matches_acceleration_prediction():

    vehicle = SimulatedVehicle(
        vehicle_id="CONSISTENCY_001",
        position=(20.0, 5.0),
        velocity=(10.0, 0.0),
        acceleration=-2.0
    )

    simulator = VehicleSimulator(vehicle)

    simulated_state = simulator.step(3.0)

    predicted_position = predict_position_with_acceleration(
        vehicle.to_vehicle_state(),
        3.0
    )

    assert simulated_state.position == predicted_position

def test_simulated_vehicle_to_vehicle_message():

    vehicle = SimulatedVehicle(
        vehicle_id="MSG_001",
        position=(30.0, 40.0),
        velocity=(10.0, 0.0),
        acceleration=2.0,
        heading=0.0,
        confidence=0.9
    )

    message = vehicle.to_vehicle_message()

    assert message.vehicle_id == "MSG_001"
    assert message.range == 50.0
    assert message.angle == 53.13
    assert message.speed == 36.0
    assert message.acceleration == 2.0
    assert message.heading == 0.0
    assert message.data_quality == 0.9


def test_vehicle_message_heading_respects_ego_heading():

    vehicle = SimulatedVehicle(
        vehicle_id="MSG_002",
        position=(20.0, 0.0),
        velocity=(0.0, 10.0),
        heading=0.0
    )

    message = vehicle.to_vehicle_message(
        ego_heading=90.0
    )

    assert message.heading == 180.0


def test_vehicle_message_zero_velocity_preserves_heading():

    vehicle = SimulatedVehicle(
        vehicle_id="MSG_003",
        position=(10.0, 0.0),
        velocity=(0.0, 0.0),
        heading=135.0
    )

    message = vehicle.to_vehicle_message()

    assert message.speed == 0.0
    assert message.heading == 135.0

def test_vehicle_message_round_trip_through_tracker():

    from backend.tracking.vehicle_tracker import VehicleTracker

    vehicle = SimulatedVehicle(
        vehicle_id="ROUNDTRIP_001",
        position=(30.0, 10.0),
        velocity=(8.0, 6.0),
        acceleration=1.0,
        heading=0.0,
        confidence=0.95
    )

    message = vehicle.to_vehicle_message(
        ego_heading=0.0
    )

    tracker = VehicleTracker()

    state = tracker.process_message(
        message,
        ego_heading=0.0
    )

    assert state is not None

    assert state.vehicle_id == vehicle.vehicle_id

    assert state.position == (
        30.0,
        10.0
    )

    assert state.velocity == (
        8.0,
        6.0
    )

    assert state.speed == 36.0

    assert state.acceleration == 1.0

    assert state.heading == 36.87

def test_vehicle_message_accepts_explicit_timestamp():

    vehicle = SimulatedVehicle(
        vehicle_id="TIME_001",
        position=(20.0, 0.0),
        velocity=(10.0, 0.0)
    )

    timestamp = datetime(
        2026,
        1,
        1,
        12,
        0,
        0
    )

    message = vehicle.to_vehicle_message(
        timestamp=timestamp
    )

    assert message.timestamp == timestamp

def test_simulator_zero_time_preserves_state():

    vehicle = SimulatedVehicle(
        vehicle_id="ZERO_TIME_001",
        position=(10.0, 20.0),
        velocity=(5.0, -2.0),
        acceleration=2.0,
        heading=337.0
    )

    simulator = VehicleSimulator(vehicle)

    state = simulator.step(0.0)

    assert state.position == (10.0, 20.0)
    assert state.velocity == (5.0, -2.0)
    assert state.speed == 19.387
    assert state.acceleration == 2.0
    assert state.heading == 337.0


def test_simulator_stationary_vehicle_remains_stationary():

    vehicle = SimulatedVehicle(
        vehicle_id="STATIONARY_001",
        position=(10.0, 20.0),
        velocity=(0.0, 0.0),
        acceleration=2.0,
        heading=90.0
    )

    simulator = VehicleSimulator(vehicle)

    state = simulator.step(5.0)

    assert state.position == (10.0, 20.0)
    assert state.velocity == (0.0, 0.0)
    assert state.speed == 0.0
    assert state.heading == 90.0