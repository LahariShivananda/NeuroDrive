from typing import List

from backend.communication.interface import (
    CommunicationInterface
)

from backend.models.vehicle import VehicleState

from backend.tracking.vehicle_registry import (
    VehicleRegistry
)

from backend.tracking.vehicle_tracker import (
    VehicleTracker
)


class TrackingPipeline:
    """
    Coordinates communication, vehicle tracking and
    vehicle registry management.

    Flow:

        CommunicationInterface
                ↓
        VehicleMessage
                ↓
        VehicleTracker
                ↓
        VehicleState
                ↓
        VehicleRegistry

    The pipeline does not depend on any specific
    communication technology.
    """

    def __init__(
        self,
        communication: CommunicationInterface,
        tracker: VehicleTracker,
        registry: VehicleRegistry
    ):
        self.communication = communication
        self.tracker = tracker
        self.registry = registry

    def process_messages(
        self,
        ego_heading: float = 0.0
    ) -> List[VehicleState]:
        """
        Receive messages, track vehicles and update
        the registry.

        Invalid messages or messages that cannot be
        converted into a VehicleState are ignored.
        """

        states = []

        messages = self.communication.receive_messages()

        for message in messages:

            state = self.tracker.process_message(
                message,
                ego_heading=ego_heading
            )

            if state is None:
                continue

            if self.registry.update(
                message,
                state
            ):
                states.append(state)

        return states

    def get_nearby_vehicles(self) -> List[VehicleState]:
        """
        Return all currently registered vehicles.
        """

        return self.registry.get_all()

    def remove_stale_vehicles(self) -> List[str]:
        """
        Remove vehicles that have not been heard from
        within the registry's stale timeout.
        """

        return self.registry.remove_stale()