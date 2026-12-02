from backend.communication.processor import (
    CommunicationProcessor
)

from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)

from backend.models.messages import VehicleMessage
from backend.tracking.vehicle_tracker import VehicleTracker


def test_processor_converts_messages_to_vehicle_states():

    messages = [
        VehicleMessage(
            vehicle_id="V001",
            speed=36.0,
            range=30.0,
            angle=0.0,
            heading=0.0
        ),
        VehicleMessage(
            vehicle_id="V002",
            speed=18.0,
            range=20.0,
            angle=90.0,
            heading=90.0
        )
    ]

    communication = SimulationCommunicationAdapter(
        messages
    )

    tracker = VehicleTracker()

    processor = CommunicationProcessor(
        communication,
        tracker
    )

    states = processor.process_messages(
        ego_heading=0.0
    )

    assert len(states) == 2

    assert states[0].vehicle_id == "V001"
    assert states[0].position == (30.0, 0.0)
    assert states[0].velocity == (10.0, 0.0)

    assert states[1].vehicle_id == "V002"
    assert abs(states[1].position[0]) < 0.001
    assert abs(states[1].position[1] - 20.0) < 0.001


def test_processor_skips_invalid_messages():

    messages = [
        VehicleMessage(
            vehicle_id="V001",
            speed=36.0
        ),
        VehicleMessage(
            vehicle_id="",
            speed=50.0
        )
    ]

    communication = SimulationCommunicationAdapter(
        messages
    )

    tracker = VehicleTracker()

    processor = CommunicationProcessor(
        communication,
        tracker
    )

    states = processor.process_messages()

    assert len(states) == 1
    assert states[0].vehicle_id == "V001"


def test_processor_uses_ego_heading():

    message = VehicleMessage(
        vehicle_id="V003",
        speed=36.0,
        heading=90.0
    )

    communication = SimulationCommunicationAdapter(
        [message]
    )

    tracker = VehicleTracker()

    processor = CommunicationProcessor(
        communication,
        tracker
    )

    states = processor.process_messages(
        ego_heading=90.0
    )

    assert len(states) == 1

    assert states[0].velocity == (
        10.0,
        0.0
    )


def test_processor_handles_empty_communication():

    communication = SimulationCommunicationAdapter()

    tracker = VehicleTracker()

    processor = CommunicationProcessor(
        communication,
        tracker
    )

    states = processor.process_messages()

    assert states == []

def test_processor_consumes_available_messages():

    message = VehicleMessage(
        vehicle_id="V004",
        speed=36.0,
        range=20.0,
        angle=0.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [message]
    )

    tracker = VehicleTracker()

    processor = CommunicationProcessor(
        communication,
        tracker
    )

    states = processor.process_messages()

    assert len(states) == 1
    assert communication.receive_messages() == []