from ml.features import (
    VehicleFeatures,
    to_feature_vector,
)


def test_feature_vector_preserves_numeric_features():
    features = VehicleFeatures(
        distance=20.0,
        relative_speed=5.0,
        closing_speed=3.0,
        ttc=4.0,
        heading_difference=30.0,
        minimum_predicted_distance=7.5,
        time_to_closest_approach=2.5,
        confidence=0.9
    )

    vector = to_feature_vector(features)

    assert vector == [
        20.0,
        5.0,
        3.0,
        4.0,
        30.0,
        7.5,
        2.5,
        0.9
    ]


def test_feature_vector_handles_missing_values():
    features = VehicleFeatures(
        distance=20.0,
        relative_speed=None,
        closing_speed=None,
        ttc=None,
        heading_difference=90.0,
        minimum_predicted_distance=None,
        time_to_closest_approach=None,
        confidence=1.0
    )

    vector = to_feature_vector(features)

    assert vector == [
        20.0,
        0.0,
        0.0,
        0.0,
        90.0,
        0.0,
        0.0,
        1.0
    ]