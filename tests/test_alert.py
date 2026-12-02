from backend.alert.alert_engine import (
    AlertEngine,
    AlertLevel,
    AlertResult
)
from backend.risk.risk_engine import RiskLevel


def test_low_risk_does_not_require_alert():

    engine = AlertEngine()

    result = engine.create_alert(
        vehicle_id="V001",
        risk_level=RiskLevel.LOW
    )

    assert isinstance(result, AlertResult)

    assert result.vehicle_id == "V001"

    assert result.risk_level == RiskLevel.LOW

    assert result.alert_level == AlertLevel.NONE

    assert result.alert_required is False


def test_medium_risk_creates_warning():

    engine = AlertEngine()

    result = engine.create_alert(
        vehicle_id="V001",
        risk_level=RiskLevel.MEDIUM
    )

    assert result.alert_level == AlertLevel.WARNING

    assert result.alert_required is True


def test_high_risk_creates_urgent_alert():

    engine = AlertEngine()

    result = engine.create_alert(
        vehicle_id="V001",
        risk_level=RiskLevel.HIGH
    )

    assert result.alert_level == AlertLevel.URGENT

    assert result.alert_required is True


def test_critical_risk_creates_critical_alert():

    engine = AlertEngine()

    result = engine.create_alert(
        vehicle_id="V001",
        risk_level=RiskLevel.CRITICAL
    )

    assert result.alert_level == AlertLevel.CRITICAL

    assert result.alert_required is True


def test_alert_engine_preserves_risk_level():

    engine = AlertEngine()

    result = engine.create_alert(
        vehicle_id="V001",
        risk_level=RiskLevel.HIGH
    )

    assert result.risk_level == RiskLevel.HIGH


def test_alert_engine_handles_multiple_vehicles():

    engine = AlertEngine()

    low = engine.create_alert(
        vehicle_id="LOW_001",
        risk_level=RiskLevel.LOW
    )

    critical = engine.create_alert(
        vehicle_id="CRITICAL_001",
        risk_level=RiskLevel.CRITICAL
    )

    assert low.vehicle_id == "LOW_001"
    assert low.alert_level == AlertLevel.NONE

    assert critical.vehicle_id == "CRITICAL_001"
    assert critical.alert_level == AlertLevel.CRITICAL

def test_alert_can_be_created_from_decision():

    from backend.decision.decision_engine import (
        DecisionEngine
    )

    decision_engine = DecisionEngine()
    alert_engine = AlertEngine()

    decision = decision_engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.HIGH
    )

    result = alert_engine.create_alert_from_decision(
        decision
    )

    assert result.vehicle_id == "V001"

    assert result.risk_level == RiskLevel.HIGH

    assert result.alert_level == AlertLevel.URGENT

    assert result.alert_required is True


def test_alert_uses_final_risk_from_decision():

    from backend.decision.decision_engine import (
        DecisionEngine
    )
    from ml.model import RiskPrediction

    decision_engine = DecisionEngine()
    alert_engine = AlertEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.CRITICAL,
        confidence=0.95
    )

    decision = decision_engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.LOW,
        ml_prediction=prediction
    )

    result = alert_engine.create_alert_from_decision(
        decision
    )

    assert decision.final_risk == RiskLevel.CRITICAL

    assert result.risk_level == RiskLevel.CRITICAL

    assert result.alert_level == AlertLevel.CRITICAL

    assert result.alert_required is True