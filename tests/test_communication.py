import pytest

from backend.communication.interface import (
    CommunicationInterface
)

from backend.models.messages import VehicleMessage


class DummyCommunicationAdapter(
    CommunicationInterface
):

    def __init__(self):
        self.messages = []

    def receive_messages(self):
        return self.messages

    def send_message(self, message):
        self.messages.append(message)
        return True


def test_communication_interface_can_be_implemented():

    adapter = DummyCommunicationAdapter()

    message = VehicleMessage(
        vehicle_id="V001",
        speed=40.0
    )

    result = adapter.send_message(message)

    assert result is True

    received = adapter.receive_messages()

    assert len(received) == 1
    assert received[0].vehicle_id == "V001"
    assert received[0].speed == 40.0


def test_communication_interface_is_abstract():

    with pytest.raises(TypeError):
        CommunicationInterface()