from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)

from backend.models.messages import VehicleMessage


def test_adapter_starts_empty():

    adapter = SimulationCommunicationAdapter()

    assert adapter.receive_messages() == []


def test_adapter_receives_initial_messages():

    message = VehicleMessage(
        vehicle_id="V001",
        speed=40.0,
        range=20.0,
        angle=0.0
    )

    adapter = SimulationCommunicationAdapter(
        [message]
    )

    messages = adapter.receive_messages()

    assert len(messages) == 1
    assert messages[0].vehicle_id == "V001"


def test_adapter_receive_consumes_messages():

    message = VehicleMessage(
        vehicle_id="V001",
        speed=40.0
    )

    adapter = SimulationCommunicationAdapter(
        [message]
    )

    first_receive = adapter.receive_messages()
    second_receive = adapter.receive_messages()

    assert len(first_receive) == 1
    assert second_receive == []


def test_adapter_can_add_message():

    adapter = SimulationCommunicationAdapter()

    message = VehicleMessage(
        vehicle_id="V002",
        speed=50.0
    )

    result = adapter.add_message(message)

    assert result is True

    messages = adapter.receive_messages()

    assert len(messages) == 1
    assert messages[0].vehicle_id == "V002"


def test_adapter_rejects_invalid_message():

    adapter = SimulationCommunicationAdapter()

    message = VehicleMessage(
        vehicle_id="",
        speed=40.0
    )

    result = adapter.add_message(message)

    assert result is False

    assert adapter.receive_messages() == []


def test_adapter_can_send_message():

    adapter = SimulationCommunicationAdapter()

    message = VehicleMessage(
        vehicle_id="V003",
        speed=30.0
    )

    result = adapter.send_message(message)

    assert result is True

    assert adapter.receive_messages() == []

    sent_messages = adapter.get_sent_messages()

    assert len(sent_messages) == 1
    assert sent_messages[0].vehicle_id == "V003"


def test_adapter_rejects_invalid_outgoing_message():

    adapter = SimulationCommunicationAdapter()

    message = VehicleMessage(
        vehicle_id="",
        speed=30.0
    )

    result = adapter.send_message(message)

    assert result is False
    assert adapter.get_sent_messages() == []


def test_adapter_can_clear_messages():

    incoming = VehicleMessage(
        vehicle_id="V004",
        speed=35.0
    )

    outgoing = VehicleMessage(
        vehicle_id="V005",
        speed=40.0
    )

    adapter = SimulationCommunicationAdapter(
        [incoming]
    )

    adapter.send_message(outgoing)

    adapter.clear_messages()

    assert adapter.receive_messages() == []
    assert adapter.get_sent_messages() == []

def test_add_scenario_messages():
    adapter = SimulationCommunicationAdapter()

    messages = [
        VehicleMessage(
            vehicle_id="V1",
            speed=36.0,
            range=20.0,
            angle=0.0
        ),
        VehicleMessage(
            vehicle_id="V2",
            speed=18.0,
            range=30.0,
            angle=45.0
        )
    ]

    added_count = adapter.add_scenario_messages(messages)

    assert added_count == 2
    assert adapter.receive_messages() == messages

def test_receive_messages_returns_independent_list():

    message = VehicleMessage(
        vehicle_id="V006",
        speed=40.0
    )

    adapter = SimulationCommunicationAdapter(
        [message]
    )

    received = adapter.receive_messages()

    received.clear()

    assert adapter.receive_messages() == []