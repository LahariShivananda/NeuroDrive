import pytest

from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel

from ml.dataset import (
    build_balanced_geometry_dataset,
    generate_front_vehicle
)
from ml.inference import RiskInference
from ml.model import RiskModel
from ml.train import (
    prepare_training_data,
    train_model
)


def create_ego():
    return EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )


def test_risk_inference_requires_model():
    model = RiskModel()

    inference = RiskInference(
        model=model
    )

    assert inference.model is model


def test_risk_inference_rejects_untrained_model():
    ego = create_ego()

    vehicle = generate_front_vehicle(
        vehicle_id="V1",
        distance=20.0,
        speed=5.0
    )

    model = RiskModel()

    inference = RiskInference(
        model=model
    )

    with pytest.raises(ValueError):
        inference.predict(
            ego_state=ego,
            vehicle_state=vehicle
        )


def test_risk_inference_uses_trained_model():
    ego = create_ego()

    vehicle = generate_front_vehicle(
        vehicle_id="V1",
        distance=20.0,
        speed=5.0
    )

    model = RiskModel()

    training_features = [
        [20.0, 5.0, 5.0, 4.0, 0.0, 0.0, 4.0, 1.0],
        [4.0, 5.0, 5.0, 0.8, 0.0, 0.0, 0.8, 1.0],
        [2.0, 5.0, 5.0, 0.4, 0.0, 0.0, 0.4, 1.0],
        [1.0, 10.0, 10.0, 0.1, 0.0, 0.0, 0.1, 1.0]
    ]

    training_labels = [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL
    ]

    model.train(
        features=training_features,
        labels=training_labels
    )

    inference = RiskInference(
        model=model
    )

    prediction = inference.predict(
        ego_state=ego,
        vehicle_state=vehicle
    )

    assert model.is_trained is True
    assert isinstance(
        prediction.risk_level,
        RiskLevel
    )
    assert 0.0 <= prediction.confidence <= 1.0

def test_risk_inference_works_with_trained_pipeline():
    ego = create_ego()

    dataset = build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=5,
        seed=42
    )

    training_data = prepare_training_data(
        dataset=dataset
    )

    model = train_model(
        training_data=training_data
    )

    inference = RiskInference(
        model=model
    )

    vehicle = generate_front_vehicle(
        vehicle_id="V1",
        distance=20.0,
        speed=5.0
    )

    prediction = inference.predict(
        ego_state=ego,
        vehicle_state=vehicle
    )

    assert model.is_trained is True
    assert prediction.risk_level in [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL
    ]
    assert 0.0 <= prediction.confidence <= 1.0