import pytest

from backend.risk.risk_engine import RiskLevel
from ml.model import RiskPrediction


def test_risk_prediction_contains_risk_level_and_confidence():
    prediction = RiskPrediction(
        risk_level=RiskLevel.HIGH,
        confidence=0.85
    )

    assert prediction.risk_level == RiskLevel.HIGH
    assert prediction.confidence == 0.85


def test_risk_model_accepts_eight_feature_vector():
    from ml.model import RiskModel

    model = RiskModel()

    features = [
        10.0,   # distance
        5.0,    # relative speed
        3.0,    # closing speed
        2.0,    # TTC
        30.0,   # heading difference
        7.0,    # minimum predicted distance
        2.5,    # time to closest approach
        0.9     # confidence
    ]

    prediction = model.predict(features)

    assert isinstance(prediction, RiskPrediction)
    assert isinstance(prediction.risk_level, RiskLevel)
    assert 0.0 <= prediction.confidence <= 1.0


def test_risk_model_rejects_wrong_feature_count():
    from ml.model import RiskModel

    model = RiskModel()

    with pytest.raises(ValueError):
        model.predict([
            10.0,
            5.0,
            3.0
        ])


def test_risk_model_can_be_trained_on_feature_vectors_and_labels():
    from ml.model import RiskModel

    model = RiskModel()

    features = [
        [30.0, 0.0, 0.0, 0.0, 30.0, 30.0, 0.0, 1.0],
        [8.0, 5.0, 5.0, 0.0, 30.0, 8.0, 2.0, 1.0],
        [4.0, 2.0, 2.0, 2.0, 30.0, 4.0, 2.0, 1.0],
        [2.0, 10.0, 10.0, 0.0, 30.0, 2.0, 0.5, 1.0],
    ]

    labels = [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL,
    ]

    model.train(
        features=features,
        labels=labels
    )

    assert model.is_trained is True


def test_trained_risk_model_predicts_a_non_low_training_example():
    from ml.model import RiskModel

    model = RiskModel()

    features = [
        [30.0, 0.0, 0.0, 0.0, 30.0, 30.0, 0.0, 1.0],
        [8.0, 5.0, 5.0, 0.0, 30.0, 8.0, 2.0, 1.0],
        [4.0, 2.0, 2.0, 2.0, 30.0, 4.0, 2.0, 1.0],
        [2.0, 10.0, 10.0, 0.0, 30.0, 2.0, 0.5, 1.0],
    ]

    labels = [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL,
    ]

    model.train(
        features=features,
        labels=labels
    )

    prediction = model.predict(
        [2.0, 10.0, 10.0, 0.0, 30.0, 2.0, 0.5, 1.0]
    )

    assert prediction.risk_level != RiskLevel.LOW
    assert prediction.confidence > 0.0