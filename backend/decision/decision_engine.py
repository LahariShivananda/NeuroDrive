from dataclasses import dataclass
from typing import Optional

from backend.risk.risk_engine import RiskLevel
from ml.model import RiskPrediction


@dataclass
class DecisionResult:
    """
    Final safety decision for one surrounding vehicle.
    """

    vehicle_id: str
    deterministic_risk: RiskLevel
    ml_risk: Optional[RiskLevel]
    ml_confidence: Optional[float]
    final_risk: RiskLevel


class DecisionEngine:
    """
    Combines deterministic risk assessment with
    optional ML risk prediction.

    The deterministic risk engine remains the
    primary safety authority.
    """

    def decide(
        self,
        vehicle_id: str,
        deterministic_risk: RiskLevel,
        ml_prediction: Optional[RiskPrediction] = None
    ) -> DecisionResult:

        ml_risk = None
        ml_confidence = None

        if ml_prediction is not None:
            ml_risk = ml_prediction.risk_level
            ml_confidence = ml_prediction.confidence

        final_risk = deterministic_risk

        if (
            ml_risk is not None
            and self._risk_priority(ml_risk)
            > self._risk_priority(deterministic_risk)
        ):
            final_risk = ml_risk

        return DecisionResult(
            vehicle_id=vehicle_id,
            deterministic_risk=deterministic_risk,
            ml_risk=ml_risk,
            ml_confidence=ml_confidence,
            final_risk=final_risk
        )

    @staticmethod
    def _risk_priority(
        risk_level: RiskLevel
    ) -> int:

        priorities = {
            RiskLevel.LOW: 0,
            RiskLevel.MEDIUM: 1,
            RiskLevel.HIGH: 2,
            RiskLevel.CRITICAL: 3
        }

        return priorities[risk_level]