from typing import Dict, List, Optional

from backend.models.vehicle import VehicleState
from backend.models.messages import VehicleMessage


class WorldModel:
    """
    Maintains NeuroDrive's current understanding of the surrounding
    traffic environment.
    """

    def __init__(self):
        self.vehicles: Dict[str, VehicleState] = {}
        self.history: Dict[str, List[VehicleState]] = {}

    def update_vehicle(self, state: VehicleState) -> None:
        """
        Add a new vehicle or update an existing vehicle.
        """

        vehicle_id = state.vehicle_id

        # Create history storage for a new vehicle
        if vehicle_id not in self.history:
            self.history[vehicle_id] = []

        # Store previous state in history
        if vehicle_id in self.vehicles:
            self.history[vehicle_id].append(
                self.vehicles[vehicle_id]
            )

        # Update current state
        self.vehicles[vehicle_id] = state

    def get_vehicle(self, vehicle_id: str) -> Optional[VehicleState]:
        """
        Return the current state of a vehicle.
        """

        return self.vehicles.get(vehicle_id)

    def get_all_vehicles(self) -> List[VehicleState]:
        """
        Return all currently tracked vehicles.
        """

        return list(self.vehicles.values())

    def get_vehicle_history(
        self,
        vehicle_id: str
    ) -> List[VehicleState]:
        """
        Return the historical states of a vehicle.
        """

        return list(self.history.get(vehicle_id, []))

    def remove_vehicle(self, vehicle_id: str) -> None:
        """
        Remove a vehicle from the active world model.
        Historical data is preserved.
        """

        self.vehicles.pop(vehicle_id, None)

    def vehicle_count(self) -> int:
        """
        Return the number of currently tracked vehicles.
        """

        return len(self.vehicles)