import pytest
from ml.model import RiskModel
from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel
from ml.dataset import build_balanced_geometry_dataset
from ml.train import (
    ModelEvaluation,
    TrainingData,
    evaluate_model,
    prepare_training_data,
    train_model
)

from ml.train import ModelEvaluation, evaluate_model


def create_dataset():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    return build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=5,
        seed=42
    )


def test_prepare_training_data_returns_training_data():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    assert isinstance(
        training_data,
        TrainingData
    )

    assert len(
        training_data.train_features
    ) > 0

    assert len(
        training_data.test_features
    ) > 0


def test_prepare_training_data_preserves_feature_count():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    for vector in training_data.train_features:
        assert len(vector) == 8

    for vector in training_data.test_features:
        assert len(vector) == 8


def test_prepare_training_data_preserves_risk_labels():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    for label in training_data.train_labels:
        assert isinstance(
            label,
            RiskLevel
        )

    for label in training_data.test_labels:
        assert isinstance(
            label,
            RiskLevel
        )


def test_prepare_training_data_is_stratified():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset,
        test_size=0.25,
        random_state=42
    )

    for risk_level in RiskLevel:

        train_count = sum(
            label == risk_level
            for label in training_data.train_labels
        )

        test_count = sum(
            label == risk_level
            for label in training_data.test_labels
        )

        assert train_count > 0
        assert test_count > 0


def test_prepare_training_data_rejects_empty_dataset():
    with pytest.raises(ValueError):
        prepare_training_data([])


def test_prepare_training_data_rejects_invalid_test_size():
    dataset = create_dataset()

    with pytest.raises(ValueError):
        prepare_training_data(
            dataset=dataset,
            test_size=0.0
        )

    with pytest.raises(ValueError):
        prepare_training_data(
            dataset=dataset,
            test_size=1.0
        )

def test_train_model_returns_trained_risk_model():
    from ml.train import train_model

    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    model = train_model(
        training_data=training_data
    )

    assert isinstance(
        model,
        RiskModel
    )

    assert model.is_trained is True

def test_evaluate_model_returns_evaluation():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    model = train_model(
        training_data=training_data
    )

    evaluation = evaluate_model(
        model=model,
        training_data=training_data
    )

    assert isinstance(
        evaluation,
        ModelEvaluation
    )


def test_evaluate_model_returns_valid_accuracy():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    model = train_model(
        training_data=training_data
    )

    evaluation = evaluate_model(
        model=model,
        training_data=training_data
    )

    assert 0.0 <= evaluation.accuracy <= 1.0


def test_evaluate_model_contains_all_risk_classes():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    model = train_model(
        training_data=training_data
    )

    evaluation = evaluate_model(
        model=model,
        training_data=training_data
    )

    for risk_level in [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL
    ]:
        assert risk_level.value in evaluation.classification_report


def test_evaluate_model_rejects_untrained_model():
    dataset = create_dataset()

    training_data = prepare_training_data(
        dataset=dataset
    )

    model = RiskModel()

    with pytest.raises(ValueError):
        evaluate_model(
            model=model,
            training_data=training_data
        )