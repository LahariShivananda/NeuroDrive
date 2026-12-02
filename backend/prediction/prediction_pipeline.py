from typing import Dict, Optional

from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.risk.risk_engine import (
    VehicleThreat,
    assess_vehicle_threat
)

from backend.world.world_state import WorldState


class PredictionPipeline:
    """
    Coordinates prediction and risk assessment for
    surrounding vehicles.

    WorldState provides the current ego vehicle and
    surrounding traffic state.

    The mathematical prediction and risk calculations
    remain inside their respective modules.
    """

    def __init__(
        self,
        time_horizon: float = 5.0,
        interval: float = 0.5
    ):
        if time_horizon <= 0:
            raise ValueError(
                "time_horizon must be positive"
            )

        if interval <= 0:
            raise ValueError(
                "interval must be positive"
            )

        self.time_horizon = time_horizon
        self.interval = interval

    def assess_vehicle(
        self,
        ego_state: EgoVehicleState,
        vehicle_state: VehicleState
    ) -> Optional[VehicleThreat]:
        """
        Assess the predicted threat posed by one
        surrounding vehicle.
        """

        return assess_vehicle_threat(
            ego_state=ego_state,
            vehicle_state=vehicle_state,
            time_horizon=self.time_horizon,
            interval=self.interval
        )

    def assess(
        self,
        world_state: WorldState
    ) -> Dict[str, VehicleThreat]:
        """
        Assess all surrounding vehicles in a WorldState.

        Returns:
            Dictionary mapping vehicle IDs to their
            corresponding threat assessments.
        """

        threats = {}

        for vehicle in world_state.get_all_vehicles():

            threat = self.assess_vehicle(
                ego_state=world_state.ego,
                vehicle_state=vehicle
            )

            if threat is not None:
                threats[vehicle.vehicle_id] = threat

        return threats