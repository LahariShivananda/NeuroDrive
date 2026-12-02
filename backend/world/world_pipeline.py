from typing import Dict, List

from backend.communication.interface import (
    CommunicationInterface
)

from backend.models.ego import (
    EgoVehicleState
)

from backend.models.vehicle import (
    VehicleState
)

from backend.perception.perception_pipeline import (
    PerceptionPipeline
)

from backend.perception.situation import (
    VehicleSituation
)

from backend.tracking.tracking_pipeline import (
    TrackingPipeline
)

from backend.tracking.vehicle_registry import (
    VehicleRegistry
)

from backend.tracking.vehicle_tracker import (
    VehicleTracker
)

from backend.world.world_model import (
    WorldModel
)

from backend.world.world_state import (
    WorldState
)

from backend.prediction.prediction_pipeline import (
    PredictionPipeline
)

from backend.risk.risk_engine import (
    VehicleThreat
)

from ml.inference import RiskInference
from ml.model import RiskModel, RiskPrediction

from backend.decision.decision_engine import (
    DecisionEngine,
    DecisionResult
)

from backend.alert.alert_engine import (
    AlertEngine,
    AlertResult
)

class WorldPipeline:
    """
    Coordinates communication, tracking, world-state
    management and perception.

    Flow:

        CommunicationInterface
                ↓
        VehicleMessage
                ↓
        VehicleTracker
                ↓
        VehicleRegistry
                ↓
        WorldModel + WorldState
                ↓
        PerceptionPipeline
                ↓
        VehicleSituation(s)
    """

    def __init__(
        self,
        communication,
        tracker,
        registry,
        world_model,
        ego,
        risk_model=None
    ):
        self.tracking_pipeline = TrackingPipeline(
            communication=communication,
            tracker=tracker,
            registry=registry
        )

        self.world_model = world_model

        self.world_state = WorldState(
            ego=ego
        )

        self.perception_pipeline = PerceptionPipeline(
            world_model=world_model
        )
        self.prediction_pipeline = PredictionPipeline()

        self.risk_inference = (
            RiskInference(risk_model)
            if risk_model is not None
            else None
        )
        self.decision_engine = DecisionEngine()
        self.alert_engine = AlertEngine()

    def process_messages(
        self,
        ego_heading: float = 0.0
    ) -> List[VehicleState]:
        """
        Receive messages, track vehicles, update the
        registry, update the world model and update
        the current world state.
        """

        states = self.tracking_pipeline.process_messages(
            ego_heading=ego_heading
        )

        for state in states:

            self.world_model.update_vehicle(
                state
            )

            self.world_state.update_vehicle(
                state
            )

        return states
    def remove_stale_vehicles(self) -> List[str]:
        """
        Remove stale vehicles from the registry,
        world model and current world state.

        Historical vehicle data is preserved by
        the world model.
        """

        stale_vehicle_ids = (
            self.tracking_pipeline.remove_stale_vehicles()
        )

        for vehicle_id in stale_vehicle_ids:

            self.world_model.remove_vehicle(
                vehicle_id
            )

            self.world_state.remove_vehicle(
                vehicle_id
            )

        return stale_vehicle_ids

    def assess_perception(
        self
    ) -> Dict[str, VehicleSituation]:
        """
        Assess all vehicles currently represented
        in the world state.
        """

        return self.perception_pipeline.assess(
            self.world_state
        )
    def assess_threats(
        self
    ) -> Dict[str, VehicleThreat]:
        """
        Assess predicted threats for all surrounding
        vehicles currently present in the world state.
        """

        return self.prediction_pipeline.assess(
            self.world_state
    )

    def assess_ml_risk(self) -> Dict[str, RiskPrediction]:
        """
        Assess ML-based risk for all surrounding vehicles.

        A trained RiskModel must be explicitly provided when
        creating the WorldPipeline.

        This method is separate from assess_threats(), which
        remains the deterministic safety assessment.
        """

        if self.risk_inference is None:
            raise ValueError(
                "A trained risk model must be provided "
                "before ML risk assessment"
            )

        predictions = {}

        for vehicle in self.world_state.get_all_vehicles():

            prediction = self.risk_inference.predict(
                ego_state=self.world_state.ego,
                vehicle_state=vehicle
            )

            predictions[vehicle.vehicle_id] = prediction

        return predictions

    def assess_decisions(
        self,
        threats: Dict[str, VehicleThreat] | None = None
    ) -> Dict[str, DecisionResult]:
        """
        Combine deterministic risk assessments with
        optional ML risk predictions.

        The deterministic risk remains the primary
        safety authority.
        """
        if threats is None:
            threats = self.assess_threats()

        ml_predictions = None

        if self.risk_inference is not None:
            ml_predictions = self.assess_ml_risk()

        decisions = {}

        for vehicle_id, threat in threats.items():

            ml_prediction = (
                ml_predictions.get(vehicle_id)
                if ml_predictions is not None
                else None
            )   

            decision = self.decision_engine.decide(
                vehicle_id=vehicle_id,
                deterministic_risk=threat.risk_level,
                ml_prediction=ml_prediction
            )

            decisions[vehicle_id] = decision

        return decisions
    def assess_alerts(
        self,
        decisions: Dict[str, DecisionResult] | None = None
    ) -> Dict[str, AlertResult]:
        """
        Convert finalized safety decisions into
        application-level alerts.

        If decisions are not provided, they are
        calculated automatically.
        """

        if decisions is None:
            decisions = self.assess_decisions()

        alerts = {}

        for vehicle_id, decision in decisions.items():

            alert = self.alert_engine.create_alert_from_decision(
                decision
            )

            alerts[vehicle_id] = alert

        return alerts

    def get_world_vehicles(
        self
    ) -> List[VehicleState]:
        """
        Return all surrounding vehicles in the
        current world state.
        """

        return self.world_state.get_all_vehicles()

    def get_vehicle(
        self,
        vehicle_id: str
    ) -> VehicleState | None:
        """
        Return one surrounding vehicle from the
        current world state.
        """

        return self.world_state.get_vehicle(
            vehicle_id
        )

    def get_world_state(
        self
    ) -> WorldState:
        """
        Return the complete current world state.
        """

        return self.world_state