from dataclasses import dataclass
from typing import Dict, List

from backend.alert.alert_engine import AlertResult
from backend.decision.decision_engine import DecisionResult
from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState
from backend.perception.situation import VehicleSituation
from backend.risk.risk_engine import VehicleThreat
from backend.world.world_pipeline import WorldPipeline


@dataclass
class RuntimeCycleResult:
    """
    Result produced by one NeuroDrive processing cycle.

    The result contains the outputs of each major
    safety-processing stage.
    """

    updated_vehicles: List[VehicleState]
    removed_vehicles: List[str]
    situations: Dict[str, VehicleSituation]
    threats: Dict[str, VehicleThreat]
    decisions: Dict[str, DecisionResult]
    alerts: Dict[str, AlertResult]


class NeuroDriveRuntime:
    """
    Orchestrates the NeuroDrive processing pipeline.

    The runtime owns the application-level execution flow,
    while WorldPipeline owns the individual backend stages.
    """

    def __init__(
        self,
        world_pipeline: WorldPipeline
    ):
        if world_pipeline is None:
            raise ValueError(
                "world_pipeline cannot be None"
            )

        self.world_pipeline = world_pipeline

    def process_cycle(
        self,
        ego_heading: float = 0.0
    ) -> RuntimeCycleResult:
        """
        Execute one complete NeuroDrive processing cycle.
        """

        updated_vehicles = (
            self.world_pipeline.process_messages(
                ego_heading=ego_heading
            )
        )

        removed_vehicles = (
            self.world_pipeline.remove_stale_vehicles()
        )

        situations = (
            self.world_pipeline.assess_perception()
        )

        threats = (
            self.world_pipeline.assess_threats()
        )

        decisions = (
            self.world_pipeline.assess_decisions(
                threats=threats
            )
        )

        alerts = (
            self.world_pipeline.assess_alerts(
                decisions=decisions
            )
        )

        return RuntimeCycleResult(
            updated_vehicles=updated_vehicles,
            removed_vehicles=removed_vehicles,
            situations=situations,
            threats=threats,
            decisions=decisions,
            alerts=alerts
        )