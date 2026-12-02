from dataclasses import dataclass
from typing import List, Sequence

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

from backend.risk.risk_engine import RiskLevel
from ml.dataset import DatasetSample
from ml.features import dataset_to_feature_vectors
from ml.model import RiskModel


@dataclass
class TrainingData:
    """
    Prepared ML training and testing data.
    """

    train_features: List[List[float]]
    test_features: List[List[float]]
    train_labels: List[RiskLevel]
    test_labels: List[RiskLevel]


def prepare_training_data(
    dataset: Sequence[DatasetSample],
    test_size: float = 0.25,
    random_state: int = 42
) -> TrainingData:
    """
    Convert a labelled NeuroDrive dataset into stratified
    training and testing data.
    """

    if not dataset:
        raise ValueError(
            "Dataset cannot be empty"
        )

    if not 0.0 < test_size < 1.0:
        raise ValueError(
            "test_size must be between 0 and 1"
        )

    features = dataset_to_feature_vectors(
        dataset
    )

    labels = [
        sample.label
        for sample in dataset
    ]

    label_values = [
        label.value
        for label in labels
    ]

    (
        train_features,
        test_features,
        train_labels,
        test_labels
    ) = train_test_split(
        features,
        label_values,
        test_size=test_size,
        random_state=random_state,
        stratify=label_values
    )

    train_labels = [
        RiskLevel(label)
        for label in train_labels
    ]

    test_labels = [
        RiskLevel(label)
        for label in test_labels
    ]

    return TrainingData(
        train_features=train_features,
        test_features=test_features,
        train_labels=train_labels,
        test_labels=test_labels
    )

def train_model(
    training_data: TrainingData
) -> RiskModel:
    """
    Train a NeuroDrive risk model using prepared training data.
    """

    model = RiskModel()

    model.train(
        features=training_data.train_features,
        labels=training_data.train_labels
    )

    return model

@dataclass
class ModelEvaluation:
    """
    Evaluation results for a trained NeuroDrive risk model.
    """

    accuracy: float
    confusion_matrix: List[List[int]]
    classification_report: dict


def evaluate_model(
    model: RiskModel,
    training_data: TrainingData
) -> ModelEvaluation:
    """
    Evaluate a trained NeuroDrive risk model on test data.
    """

    if not model.is_trained:
        raise ValueError(
            "Model must be trained before evaluation"
        )

    predictions = [
        model.predict(vector).risk_level
        for vector in training_data.test_features
    ]

    actual_values = [
        label.value
        for label in training_data.test_labels
    ]

    predicted_values = [
        prediction.value
        for prediction in predictions
    ]

    labels = [
        RiskLevel.LOW.value,
        RiskLevel.MEDIUM.value,
        RiskLevel.HIGH.value,
        RiskLevel.CRITICAL.value
    ]

    return ModelEvaluation(
        accuracy=round(
            accuracy_score(
                actual_values,
                predicted_values
            ),
            3
        ),
        confusion_matrix=confusion_matrix(
            actual_values,
            predicted_values,
            labels=labels
        ).tolist(),
        classification_report=classification_report(
            actual_values,
            predicted_values,
            labels=labels,
            output_dict=True,
            zero_division=0
        )
    )