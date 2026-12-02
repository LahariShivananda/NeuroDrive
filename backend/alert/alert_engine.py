from dataclasses import dataclass
from enum import Enum

from backend.risk.risk_engine import RiskLevel

from backend.decision.decision_engine import DecisionResult


class AlertLevel(Enum):
    """
    Alert severity produced from a final risk level.
    """

    NONE = "NONE"
    WARNING = "WARNING"
    URGENT = "URGENT"
    CRITICAL = "CRITICAL"


@dataclass
class AlertResult:
    """
    Alert state for one surrounding vehicle.
    """

    vehicle_id: str
    risk_level: RiskLevel
    alert_level: AlertLevel
    alert_required: bool


class AlertEngine:
    """
    Converts a finalized risk level into an
    application-level alert state.

    This class does not calculate risk.
    """

    def create_alert(
        self,
        vehicle_id: str,
        risk_level: RiskLevel
    ) -> AlertResult:

        if risk_level == RiskLevel.LOW:

            alert_level = AlertLevel.NONE

        elif risk_level == RiskLevel.MEDIUM:

            alert_level = AlertLevel.WARNING

        elif risk_level == RiskLevel.HIGH:

            alert_level = AlertLevel.URGENT

        elif risk_level == RiskLevel.CRITICAL:

            alert_level = AlertLevel.CRITICAL

        else:
            raise ValueError(
                f"Unsupported risk level: {risk_level}"
            )

        return AlertResult(
            vehicle_id=vehicle_id,
            risk_level=risk_level,
            alert_level=alert_level,
            alert_required=(
                alert_level != AlertLevel.NONE
            )
        )

    def create_alert_from_decision(
        self,
        decision: DecisionResult
    ) -> AlertResult:
        """
        Convert a finalized DecisionResult into an alert.
        """

        return self.create_alert(
            vehicle_id=decision.vehicle_id,
            risk_level=decision.final_risk
        )