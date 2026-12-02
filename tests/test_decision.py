from backend.decision.decision_engine import (
    DecisionEngine,
    DecisionResult
)
from backend.risk.risk_engine import RiskLevel
from ml.model import RiskPrediction


def test_decision_preserves_deterministic_risk_without_ml():

    engine = DecisionEngine()

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.HIGH
    )

    assert isinstance(result, DecisionResult)

    assert result.vehicle_id == "V001"

    assert result.deterministic_risk == (
        RiskLevel.HIGH
    )

    assert result.ml_risk is None

    assert result.ml_confidence is None

    assert result.final_risk == (
        RiskLevel.HIGH
    )


def test_decision_uses_ml_when_it_raises_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.HIGH,
        confidence=0.95
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.LOW,
        ml_prediction=prediction
    )

    assert result.deterministic_risk == (
        RiskLevel.LOW
    )

    assert result.ml_risk == (
        RiskLevel.HIGH
    )

    assert result.ml_confidence == 0.95

    assert result.final_risk == (
        RiskLevel.HIGH
    )


def test_decision_does_not_allow_ml_to_lower_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.LOW,
        confidence=0.99
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.HIGH,
        ml_prediction=prediction
    )

    assert result.final_risk == (
        RiskLevel.HIGH
    )


def test_decision_preserves_critical_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.LOW,
        confidence=0.99
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.CRITICAL,
        ml_prediction=prediction
    )

    assert result.final_risk == (
        RiskLevel.CRITICAL
    )


def test_decision_uses_ml_when_risks_are_equal():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.MEDIUM,
        confidence=0.80
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.MEDIUM,
        ml_prediction=prediction
    )

    assert result.final_risk == (
        RiskLevel.MEDIUM
    )

    assert result.ml_risk == (
        RiskLevel.MEDIUM
    )

    assert result.ml_confidence == 0.80

def test_decision_engine_handles_multiple_vehicles():

    engine = DecisionEngine()

    low = engine.decide(
        vehicle_id="LOW_001",
        deterministic_risk=RiskLevel.LOW
    )

    critical = engine.decide(
        vehicle_id="CRITICAL_001",
        deterministic_risk=RiskLevel.CRITICAL
    )

    assert low.vehicle_id == "LOW_001"
    assert low.final_risk == RiskLevel.LOW

    assert critical.vehicle_id == "CRITICAL_001"
    assert critical.final_risk == RiskLevel.CRITICAL

def test_decision_ml_critical_can_raise_low_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.CRITICAL,
        confidence=0.10
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.LOW,
        ml_prediction=prediction
    )

    assert result.final_risk == RiskLevel.CRITICAL


def test_decision_ml_medium_can_raise_low_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.MEDIUM,
        confidence=0.50
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.LOW,
        ml_prediction=prediction
    )

    assert result.final_risk == RiskLevel.MEDIUM


def test_decision_ml_high_can_raise_medium_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.HIGH,
        confidence=0.60
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.MEDIUM,
        ml_prediction=prediction
    )

    assert result.final_risk == RiskLevel.HIGH


def test_decision_ml_low_cannot_lower_medium_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.LOW,
        confidence=0.01
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.MEDIUM,
        ml_prediction=prediction
    )

    assert result.final_risk == RiskLevel.MEDIUM


def test_decision_ml_medium_cannot_lower_critical_risk():

    engine = DecisionEngine()

    prediction = RiskPrediction(
        risk_level=RiskLevel.MEDIUM,
        confidence=1.0
    )

    result = engine.decide(
        vehicle_id="V001",
        deterministic_risk=RiskLevel.CRITICAL,
        ml_prediction=prediction
    )

    assert result.final_risk == RiskLevel.CRITICAL