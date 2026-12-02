from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier

from backend.risk.risk_engine import RiskLevel


@dataclass
class RiskPrediction:
    """
    Output produced by the ML risk prediction model.
    """

    risk_level: RiskLevel
    confidence: float


class RiskModel:
    """
    Random Forest based risk prediction model.

    The deterministic NeuroDrive risk engine remains
    the primary safety authority. This model provides
    learned risk estimation from numerical features.
    """

    FEATURE_COUNT = 8

    def __init__(self):
        self.is_trained = False

        self._model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

    def train(
        self,
        features: list[list[float]],
        labels: list[RiskLevel]
    ) -> None:
        """
        Train the Random Forest risk classifier.
        """

        if len(features) != len(labels):
            raise ValueError(
                "Number of feature vectors must match number of labels"
            )

        if not features:
            raise ValueError(
                "Training data cannot be empty"
            )

        for vector in features:
            if len(vector) != self.FEATURE_COUNT:
                raise ValueError(
                    f"Expected {self.FEATURE_COUNT} features"
                )

        label_values = [
            label.value
            for label in labels
        ]

        self._model.fit(
            features,
            label_values
        )

        self.is_trained = True

    def predict(
        self,
        features: list[float]
    ) -> RiskPrediction:
        """
        Predict a risk level from one feature vector.
        """

        if len(features) != self.FEATURE_COUNT:
            raise ValueError(
                f"Expected {self.FEATURE_COUNT} features"
            )

        if not self.is_trained:
            return RiskPrediction(
                risk_level=RiskLevel.LOW,
                confidence=0.0
            )

        predicted_label = self._model.predict(
            [features]
        )[0]

        probabilities = self._model.predict_proba(
            [features]
        )[0]

        confidence = float(
            max(probabilities)
        )

        return RiskPrediction(
            risk_level=RiskLevel(predicted_label),
            confidence=round(confidence, 3)
        )