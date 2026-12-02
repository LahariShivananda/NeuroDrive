from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from ml.features import (
    extract_vehicle_features,
    to_feature_vector
)

from ml.model import (
    RiskModel,
    RiskPrediction
)


class RiskInference:
    """
    Runtime interface for ML-based risk prediction.

    This class does not calculate risk itself.
    It uses the established feature extraction pipeline
    and a trained RiskModel.
    """

    def __init__(
        self,
        model: RiskModel
    ):
        self.model = model

    def predict(
        self,
        ego_state: EgoVehicleState,
        vehicle_state: VehicleState
    ) -> RiskPrediction:
        """
        Predict the ML risk level for one surrounding vehicle.
        """

        if not self.model.is_trained:
            raise ValueError(
                "Risk model must be trained before inference"
            )

        features = extract_vehicle_features(
            ego=ego_state,
            vehicle=vehicle_state
        )

        feature_vector = to_feature_vector(
            features
        )

        return self.model.predict(
            feature_vector
        )