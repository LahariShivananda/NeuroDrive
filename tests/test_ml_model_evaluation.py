from sklearn.model_selection import train_test_split

from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel
from ml.dataset import build_balanced_geometry_dataset
from ml.features import dataset_to_feature_vectors
from ml.model import RiskModel
from sklearn.metrics import accuracy_score

def test_risk_model_evaluation_diagnostic():
    from sklearn.metrics import classification_report, confusion_matrix

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    dataset = build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=50,
        seed=42
    )

    features = dataset_to_feature_vectors(dataset)
    labels = [sample.label for sample in dataset]

    label_values = [label.value for label in labels]

    (
        train_features,
        test_features,
        train_labels,
        test_labels
    ) = train_test_split(
        features,
        label_values,
        test_size=0.25,
        random_state=42,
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

    model = RiskModel()

    model.train(
        features=train_features,
        labels=train_labels
    )

    predictions = [
        model.predict(vector).risk_level
        for vector in test_features
    ]

    actual_values = [
        label.value
        for label in test_labels
    ]

    predicted_values = [
        prediction.value
        for prediction in predictions
    ]

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            actual_values,
            predicted_values,
            labels=[
                RiskLevel.LOW.value,
                RiskLevel.MEDIUM.value,
                RiskLevel.HIGH.value,
                RiskLevel.CRITICAL.value
            ]
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            actual_values,
            predicted_values,
            labels=[
                RiskLevel.LOW.value,
                RiskLevel.MEDIUM.value,
                RiskLevel.HIGH.value,
                RiskLevel.CRITICAL.value
            ],
            zero_division=0
        )
    )

    assert len(predictions) == len(test_labels)


def test_risk_model_recognizes_all_risk_classes():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    dataset = build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=50,
        seed=42
    )

    features = dataset_to_feature_vectors(dataset)
    labels = [sample.label for sample in dataset]

    label_values = [label.value for label in labels]

    (
        train_features,
        test_features,
        train_labels,
        test_labels
    ) = train_test_split(
        features,
        label_values,
        test_size=0.25,
        random_state=42,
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

    model = RiskModel()

    model.train(
        features=train_features,
        labels=train_labels
    )

    predictions = [
        model.predict(vector).risk_level
        for vector in test_features
    ]

    for risk_level in [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL
    ]:
        actual_count = sum(
            label == risk_level
            for label in test_labels
        )

        predicted_count = sum(
            prediction == risk_level
            for prediction in predictions
        )

        assert actual_count > 0
        assert predicted_count > 0

def test_risk_model_generalizes_to_independent_dataset():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    training_dataset = build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=50,
        seed=42
    )

    test_dataset = build_balanced_geometry_dataset(
        ego=ego,
        samples_per_combination=50,
        seed=43
    )

    model = RiskModel()

    model.train(
        features=dataset_to_feature_vectors(
            training_dataset
        ),
        labels=[
            sample.label
            for sample in training_dataset
        ]
    )

    actual = [
        sample.label.value
        for sample in test_dataset
    ]

    predicted = [
        model.predict(vector).risk_level.value
        for vector in dataset_to_feature_vectors(
            test_dataset
        )
    ]

    accuracy = accuracy_score(
        actual,
        predicted
    )

    assert accuracy >= 0.95