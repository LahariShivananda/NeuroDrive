from typing import List

from backend.communication.interface import (
    CommunicationInterface
)

from backend.models.messages import VehicleMessage



class SimulationCommunicationAdapter(
    CommunicationInterface
):
    """
    Communication adapter used for simulation and testing.

    It provides VehicleMessage objects without requiring
    real communication hardware.

    Incoming and outgoing messages are kept separate so that
    transmitted messages are not automatically treated as
    received messages.
    """

    def __init__(
        self,
        messages: List[VehicleMessage] | None = None
    ):
        self._incoming_messages = list(messages or [])
        self._outgoing_messages: List[VehicleMessage] = []

    def receive_messages(self) -> List[VehicleMessage]:
        """
        Return all currently available incoming messages.
        """

        messages = list(self._incoming_messages)
        self._incoming_messages.clear()

        return messages

    def send_message(
        self,
        message: VehicleMessage
    ) -> bool:
        """
        Store a simulated outgoing message.

        In a real adapter this method would transmit the
        message through the communication hardware.
        """

        if not message.is_valid():
            return False

        self._outgoing_messages.append(message)

        return True

    def add_message(
        self,
        message: VehicleMessage
    ) -> bool:
        """
        Add a simulated incoming vehicle message.

        Returns False if the message is invalid.
        """

        if not message.is_valid():
            return False

        self._incoming_messages.append(message)

        return True

    def add_scenario_messages(
        self,
        messages: List[VehicleMessage]
    ) -> int:
        """
        Add multiple simulated incoming vehicle messages.

        Returns the number of valid messages added.
        """

        added_count = 0

        for message in messages:
            if self.add_message(message):
                added_count += 1

        return added_count

    def get_sent_messages(self) -> List[VehicleMessage]:
        """
        Return all simulated outgoing messages.
        """

        return list(self._outgoing_messages)

    def clear_messages(self) -> None:
        """
        Remove all simulated incoming and outgoing messages.
        """

        self._incoming_messages.clear()
        self._outgoing_messages.clear()
