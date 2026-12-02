from datetime import datetime
from typing import Dict, List, Optional

from backend.models.messages import VehicleMessage
from backend.models.vehicle import VehicleState


class VehicleRegistry:
    """
    Maintains the current set of nearby vehicles.

    The registry acts as the bridge between incoming V2V
    messages and the NeuroDrive world model.
    """

    def __init__(
        self,
        stale_timeout: float = 3.0
    ):
        """
        stale_timeout:
            Number of seconds after which a vehicle is
            considered stale if no new message is received.
        """

        if stale_timeout <= 0:
            raise ValueError(
                "stale_timeout must be positive"
            )

        self.stale_timeout = stale_timeout

        self._vehicles: Dict[str, VehicleState] = {}

        self._last_seen: Dict[str, datetime] = {}

    # --------------------------------------------------
    # Add or update vehicle
    # --------------------------------------------------

    def update(
        self,
        message: VehicleMessage,
        state: VehicleState
    ) -> bool:
        """
        Add or update a vehicle.

        Returns False when the message is invalid.
        """

        if not message.is_valid():
            return False

        if message.vehicle_id != state.vehicle_id:
            return False
        existing_timestamp = self._last_seen.get(
            message.vehicle_id
        )

        if (
            existing_timestamp is not None
            and message.timestamp < existing_timestamp
        ):
            return False

        self._vehicles[
            message.vehicle_id
        ] = state

        self._last_seen[
            message.vehicle_id
        ] = message.timestamp

        return True

    # --------------------------------------------------
    # Get vehicle
    # --------------------------------------------------

    def get(
        self,
        vehicle_id: str
    ) -> Optional[VehicleState]:

        return self._vehicles.get(
            vehicle_id
        )

    # --------------------------------------------------
    # Get all vehicles
    # --------------------------------------------------

    def get_all(self) -> List[VehicleState]:

        return list(
            self._vehicles.values()
        )

    # --------------------------------------------------
    # Number of tracked vehicles
    # --------------------------------------------------

    def count(self) -> int:

        return len(
            self._vehicles
        )

    # --------------------------------------------------
    # Remove a vehicle
    # --------------------------------------------------

    def remove(
        self,
        vehicle_id: str
    ) -> bool:

        existed = (
            vehicle_id in self._vehicles
        )

        self._vehicles.pop(
            vehicle_id,
            None
        )

        self._last_seen.pop(
            vehicle_id,
            None
        )

        return existed

    # --------------------------------------------------
    # Remove stale vehicles
    # --------------------------------------------------

    def remove_stale(
        self,
        current_time: Optional[datetime] = None
    ) -> List[str]:
        """
        Remove vehicles that have not transmitted
        within the configured timeout.

        Returns the IDs of removed vehicles.
        """

        if current_time is None:
            current_time = datetime.now()

        stale_ids = []

        for vehicle_id, last_seen in list(
            self._last_seen.items()
        ):

            age = (
                current_time - last_seen
            ).total_seconds()

            if age > self.stale_timeout:

                stale_ids.append(
                    vehicle_id
                )

        for vehicle_id in stale_ids:

            self.remove(
                vehicle_id
            )

        return stale_ids

    # --------------------------------------------------
    # Last-seen time
    # --------------------------------------------------

    def last_seen(
        self,
        vehicle_id: str
    ) -> Optional[datetime]:

        return self._last_seen.get(
            vehicle_id
        )