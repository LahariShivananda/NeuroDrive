from typing import Dict, Optional

from backend.models.vehicle import VehicleState
from backend.world.world_model import WorldModel
from backend.world.world_state import WorldState

from backend.perception.situation import (
    VehicleSituation,
    assess_vehicle_situation
)


class WorldPerception:
    """
    Performs perception for all surrounding vehicles
    contained in a WorldState.

    The current state comes from WorldState.

    Historical vehicle states, when available, come from
    WorldModel.
    """

    def __init__(
        self,
        world_model: Optional[WorldModel] = None
    ):
        self.world_model = world_model

    def assess(
        self,
        world_state: WorldState
    ) -> Dict[str, VehicleSituation]:
        """
        Assess every surrounding vehicle in the world state.

        If a WorldModel is available, the most recent historical
        state is supplied to the single-vehicle perception logic.

        Returns:
            A dictionary mapping vehicle IDs to their
            corresponding VehicleSituation.
        """

        situations = {}

        for vehicle in world_state.get_all_vehicles():

            previous = self._get_previous_state(
                vehicle.vehicle_id
            )

            situation = assess_vehicle_situation(
                ego=world_state.ego,
                current=vehicle,
                previous=previous
            )

            situations[vehicle.vehicle_id] = situation

        return situations

    def _get_previous_state(
        self,
        vehicle_id: str
    ) -> Optional[VehicleState]:
        """
        Return the most recent historical state for a vehicle.

        Returns None when no history is available.
        """

        if self.world_model is None:
            return None

        history = self.world_model.get_vehicle_history(
            vehicle_id
        )

        if not history:
            return None

        return history[-1]