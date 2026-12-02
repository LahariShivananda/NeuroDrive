from typing import List

from backend.communication.interface import (
    CommunicationInterface
)

from backend.models.vehicle import VehicleState
from backend.tracking.vehicle_tracker import VehicleTracker


class CommunicationProcessor:
    """
    Connects the communication layer with the vehicle tracker.

    The processor receives normalized VehicleMessage objects
    from a CommunicationInterface implementation and passes
    them to the VehicleTracker.

    Communication technology remains completely hidden from
    the tracking layer.
    """

    def __init__(
        self,
        communication: CommunicationInterface,
        tracker: VehicleTracker
    ):
        self.communication = communication
        self.tracker = tracker

    def process_messages(
        self,
        ego_heading: float = 0.0
    ) -> List[VehicleState]:
        """
        Receive all currently available messages and convert
        them into VehicleState objects.
        """

        states = []

        messages = self.communication.receive_messages()

        for message in messages:

            state = self.tracker.process_message(
                message,
                ego_heading=ego_heading
            )

            if state is not None:
                states.append(state)

        return states