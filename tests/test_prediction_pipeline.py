from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.prediction.prediction_pipeline import (
    PredictionPipeline
)

from backend.risk.risk_engine import RiskLevel

from backend.world.world_state import WorldState


def test_prediction_pipeline_assesses_vehicle():

    world_state = WorldState(
        ego=EgoVehicleState(
            velocity=(10.0, 0.0)
        )
    )

    world_state.update_vehicle(
        VehicleState(
            vehicle_id="V001",
            position=(30.0, 0.0),
            velocity=(12.0, 0.0)
        )
    )

    pipeline = PredictionPipeline(
        time_horizon=5.0,
        interval=0.5
    )

    threats = pipeline.assess(
        world_state
    )

    assert len(threats) == 1

    threat = threats["V001"]

    assert threat.vehicle_id == "V001"

    assert threat.minimum_distance == 30.0

    assert threat.time_to_closest_approach == 0.0

    assert threat.risk_level == RiskLevel.LOW


def test_prediction_pipeline_assesses_multiple_vehicles():

    world_state = WorldState(
        ego=EgoVehicleState(
            velocity=(10.0, 0.0)
        )
    )

    world_state.update_vehicle(
        VehicleState(
            vehicle_id="V001",
            position=(30.0, 0.0),
            velocity=(12.0, 0.0)
        )
    )

    world_state.update_vehicle(
        VehicleState(
            vehicle_id="V002",
            position=(50.0, 0.0),
            velocity=(-10.0, 0.0)
        )
    )

    pipeline = PredictionPipeline(
        time_horizon=5.0,
        interval=0.5
    )

    threats = pipeline.assess(
        world_state
    )

    assert set(threats.keys()) == {
        "V001",
        "V002"
    }

    assert threats["V001"].risk_level == (
        RiskLevel.LOW
    )

    assert threats["V002"].risk_level == (
        RiskLevel.CRITICAL
    )


def test_prediction_pipeline_ignores_vehicle_without_position():

    world_state = WorldState(
        ego=EgoVehicleState(
            velocity=(10.0, 0.0)
        )
    )

    world_state.update_vehicle(
        VehicleState(
            vehicle_id="V001",
            position=None,
            velocity=(12.0, 0.0)
        )
    )

    pipeline = PredictionPipeline()

    threats = pipeline.assess(
        world_state
    )

    assert threats == {}


def test_prediction_pipeline_rejects_invalid_configuration():

    try:
        PredictionPipeline(
            time_horizon=0
        )
        assert False
    except ValueError:
        pass

    try:
        PredictionPipeline(
            interval=0
        )
        assert False
    except ValueError:
        pass

def test_prediction_pipeline_uses_acceleration_vectors_for_different_headings():

    world_state = WorldState(
        ego=EgoVehicleState(
            velocity=(10.0, 0.0),
            acceleration=-2.0
        )
    )

    world_state.update_vehicle(
        VehicleState(
            vehicle_id="V_CROSS",
            position=(20.0, -10.0),
            velocity=(0.0, 10.0),
            acceleration=-4.0
        )
    )

    pipeline = PredictionPipeline(
        time_horizon=5.0,
        interval=0.5
    )

    threats = pipeline.assess(
        world_state
    )

    assert len(threats) == 1

    threat = threats["V_CROSS"]

    assert threat.time_to_closest_approach == 5.0

    assert threat.minimum_distance == 11.18