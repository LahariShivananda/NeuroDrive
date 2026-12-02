from dataclasses import dataclass, field
from typing import Dict, List, Optional

from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState


@dataclass
class WorldState:
    """
    Represents the complete current state of the NeuroDrive world.

    The ego vehicle is stored separately from surrounding vehicles
    because it has a different role in the system.

    The surrounding vehicles are represented by their vehicle IDs.
    """

    ego: EgoVehicleState
    vehicles: Dict[str, VehicleState] = field(
        default_factory=dict
    )

    def update_vehicle(
        self,
        state: VehicleState
    ) -> None:
        """
        Add or update a surrounding vehicle.
        """

        self.vehicles[state.vehicle_id] = state

    def get_vehicle(
        self,
        vehicle_id: str
    ) -> Optional[VehicleState]:
        """
        Return one surrounding vehicle.
        """

        return self.vehicles.get(vehicle_id)

    def get_all_vehicles(
        self
    ) -> List[VehicleState]:
        """
        Return all surrounding vehicles.
        """

        return list(self.vehicles.values())

    def vehicle_count(self) -> int:
        """
        Return the number of surrounding vehicles.
        """

        return len(self.vehicles)

    def remove_vehicle(
        self,
        vehicle_id: str
    ) -> bool:
        """
        Remove a surrounding vehicle.

        Returns True if the vehicle existed.
        """

        if vehicle_id not in self.vehicles:
            return False

        del self.vehicles[vehicle_id]

        return True