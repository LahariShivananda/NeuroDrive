from abc import ABC, abstractmethod
from typing import List

from backend.models.messages import VehicleMessage


class CommunicationInterface(ABC):
    """
    Abstract interface for receiving vehicle-to-vehicle messages.

    NeuroDrive core code depends on this interface instead of
    depending on a specific communication technology.

    Future implementations may include:

        - DSRC
        - C-V2X
        - 5G
        - Custom radio
        - Hardware test adapters
        - Simulation adapters
    """

    @abstractmethod
    def receive_messages(self) -> List[VehicleMessage]:
        """
        Receive available messages from nearby vehicles.

        Returns:
            A list of normalized VehicleMessage objects.
        """
        raise NotImplementedError

    @abstractmethod
    def send_message(self, message: VehicleMessage) -> bool:
        """
        Send a VehicleMessage to another vehicle or
        communication system.

        Returns:
            True if the message was accepted for transmission,
            otherwise False.
        """
        raise NotImplementedError