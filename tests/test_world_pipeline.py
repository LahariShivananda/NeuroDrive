from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)

from backend.models.messages import VehicleMessage

from backend.tracking.vehicle_registry import (
    VehicleRegistry
)

from backend.tracking.vehicle_tracker import (
    VehicleTracker
)

from backend.world.world_model import (
    WorldModel
)

from backend.world.world_pipeline import (
    WorldPipeline
)

from backend.models.ego import EgoVehicleState

from backend.perception.direction import (
    MotionRelation
)

from backend.risk.risk_engine import (
    RiskLevel
)

import pytest

from ml.model import RiskModel

def test_world_pipeline_updates_world_model():

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            ),
            VehicleMessage(
                vehicle_id="V002",
                speed=18.0,
                range=20.0,
                angle=90.0,
                heading=90.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=EgoVehicleState()
    )

    states = pipeline.process_messages()

    assert len(states) == 2

    assert world_model.vehicle_count() == 2

    vehicle = world_model.get_vehicle("V001")

    assert vehicle is not None
    assert vehicle.position == (30.0, 0.0)
    assert vehicle.speed == 36.0


def test_world_pipeline_updates_vehicle_history():

    communication = SimulationCommunicationAdapter()

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=EgoVehicleState()
    )

    communication.add_message(
        VehicleMessage(
            vehicle_id="V001",
            speed=36.0,
            range=30.0,
            angle=0.0,
            heading=0.0
        )
    )

    pipeline.process_messages()

    communication.clear_messages()

    communication.add_message(
        VehicleMessage(
            vehicle_id="V001",
            speed=45.0,
            range=20.0,
            angle=0.0,
            heading=0.0
        )
    )

    pipeline.process_messages()

    history = world_model.get_vehicle_history(
        "V001"
    )

    assert len(history) == 1

    assert history[0].position == (
        30.0,
        0.0
    )

    current = world_model.get_vehicle(
        "V001"
    )

    assert current is not None
    assert current.position == (
        20.0,
        0.0
    )


def test_world_pipeline_returns_world_vehicles():

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0
            ),
            VehicleMessage(
                vehicle_id="V002",
                speed=45.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=EgoVehicleState()
    )

    pipeline.process_messages()

    vehicles = pipeline.get_world_vehicles()

    assert len(vehicles) == 2

    ids = {
        vehicle.vehicle_id
        for vehicle in vehicles
    }

    assert ids == {
        "V001",
        "V002"
    }


def test_world_pipeline_get_vehicle():

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=EgoVehicleState()
    )

    pipeline.process_messages()

    vehicle = pipeline.get_vehicle(
        "V001"
    )

    assert vehicle is not None
    assert vehicle.vehicle_id == "V001"


def test_world_pipeline_handles_empty_communication():

    communication = SimulationCommunicationAdapter()

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=EgoVehicleState()
    )

    states = pipeline.process_messages()

    assert states == []
    assert world_model.vehicle_count() == 0

def test_world_pipeline_creates_world_state():

    ego = EgoVehicleState(
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    world_state = pipeline.get_world_state()

    assert world_state.ego == ego

    assert world_state.vehicle_count() == 1

    vehicle = world_state.get_vehicle("V001")

    assert vehicle is not None
    assert vehicle.position == (
        30.0,
        0.0
    )


def test_world_pipeline_world_state_tracks_multiple_vehicles():

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0
            ),
            VehicleMessage(
                vehicle_id="V002",
                speed=45.0
            ),
            VehicleMessage(
                vehicle_id="V003",
                speed=20.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=EgoVehicleState()
    )

    pipeline.process_messages()

    world_state = pipeline.get_world_state()

    assert world_state.vehicle_count() == 3

    ids = {
        vehicle.vehicle_id
        for vehicle in world_state.get_all_vehicles()
    }

    assert ids == {
        "V001",
        "V002",
        "V003"
    }

def test_world_pipeline_assesses_perception():

    ego = EgoVehicleState(
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    situations = pipeline.assess_perception()

    assert len(situations) == 1

    assert situations["V001"].vehicle_id == (
        "V001"
    )

    assert situations["V001"].motion_relation == (
        MotionRelation.SAME_DIRECTION
    )


def test_world_pipeline_perception_uses_history():

    ego = EgoVehicleState(
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter()

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    communication.add_message(
        VehicleMessage(
            vehicle_id="V001",
            speed=36.0,
            range=30.0,
            angle=0.0,
            heading=0.0
        )
    )

    pipeline.process_messages()

    communication.clear_messages()

    communication.add_message(
        VehicleMessage(
            vehicle_id="V001",
            speed=36.0,
            range=20.0,
            angle=0.0,
            heading=0.0
        )
    )

    pipeline.process_messages()

    situations = pipeline.assess_perception()

    assert situations["V001"].motion_relation == (
        MotionRelation.APPROACHING
    )


def test_world_pipeline_perception_handles_multiple_vehicles():

    ego = EgoVehicleState(
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            ),
            VehicleMessage(
                vehicle_id="V002",
                speed=36.0,
                range=40.0,
                angle=0.0,
                heading=180.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    situations = pipeline.assess_perception()

    assert len(situations) == 2

    assert situations["V001"].motion_relation == (
        MotionRelation.SAME_DIRECTION
    )

    assert situations["V002"].motion_relation == (
        MotionRelation.ONCOMING
    )

def test_world_pipeline_assesses_threats():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    threats = pipeline.assess_threats()

    assert len(threats) == 1

    assert "V001" in threats

    assert threats["V001"].vehicle_id == (
        "V001"
    )

    assert threats["V001"].risk_level == (
        RiskLevel.LOW
    )

def test_world_pipeline_detects_oncoming_threat():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="ONCOMING",
                speed=36.0,
                range=50.0,
                angle=0.0,
                heading=180.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    threats = pipeline.assess_threats()

    assert len(threats) == 1

    threat = threats["ONCOMING"]

    assert threat.risk_level == (
        RiskLevel.CRITICAL
    )

    assert threat.minimum_distance == 0.0

    assert threat.time_to_closest_approach == 2.5

def test_world_pipeline_handles_different_heading_acceleration():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=-2.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V_CROSS",
                speed=36.0,
                acceleration=-4.0,
                range=22.360679775,
                angle=-26.565051177,
                heading=90.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    threats = pipeline.assess_threats()

    assert len(threats) == 1

    threat = threats["V_CROSS"]

    assert threat.time_to_closest_approach == 5.0

    assert threat.minimum_distance == 11.18

def test_world_pipeline_assesses_ml_risk():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    model = RiskModel()

    training_features = [
        [30.0, 0.0, 0.0, 0.0, 30.0, 30.0, 5.0, 1.0],
        [10.0, 5.0, 5.0, 2.0, 0.0, 10.0, 2.0, 1.0],
        [5.0, 8.0, 8.0, 0.6, 0.0, 5.0, 0.6, 1.0],
        [2.0, 10.0, 10.0, 0.2, 180.0, 0.0, 0.2, 1.0]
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

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego,
        risk_model=model
    )

    pipeline.process_messages()

    predictions = pipeline.assess_ml_risk()

    assert len(predictions) == 1

    assert "V001" in predictions

    prediction = predictions["V001"]

    assert prediction.risk_level in [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL
    ]

    assert 0.0 <= prediction.confidence <= 1.0


def test_world_pipeline_ml_risk_requires_model():

    communication = SimulationCommunicationAdapter()

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=EgoVehicleState()
    )

    with pytest.raises(ValueError):
        pipeline.assess_ml_risk()

def test_world_pipeline_assesses_decisions_without_ml():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    decisions = pipeline.assess_decisions()

    assert len(decisions) == 1

    decision = decisions["V001"]

    assert decision.vehicle_id == "V001"

    assert decision.deterministic_risk == (
        RiskLevel.LOW
    )

    assert decision.ml_risk is None

    assert decision.ml_confidence is None

    assert decision.final_risk == (
        RiskLevel.LOW
    )


def test_world_pipeline_assesses_decisions_with_ml():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    model = RiskModel()

    training_features = [
        [30.0, 0.0, 0.0, 0.0, 0.0, 30.0, 5.0, 1.0],
        [20.0, 5.0, 5.0, 2.0, 0.0, 15.0, 2.0, 1.0],
        [5.0, 8.0, 8.0, 0.6, 0.0, 5.0, 0.6, 1.0],
        [2.0, 10.0, 10.0, 0.2, 180.0, 0.0, 0.2, 1.0]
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

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego,
        risk_model=model
    )

    pipeline.process_messages()

    decisions = pipeline.assess_decisions()

    assert len(decisions) == 1

    decision = decisions["V001"]

    assert decision.vehicle_id == "V001"

    assert decision.deterministic_risk == (
        RiskLevel.LOW
    )

    assert decision.ml_risk is not None

    assert decision.ml_confidence is not None

    assert decision.final_risk in [
        RiskLevel.LOW,
        RiskLevel.MEDIUM,
        RiskLevel.HIGH,
        RiskLevel.CRITICAL
    ]

def test_world_pipeline_assesses_alerts_without_ml():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    alerts = pipeline.assess_alerts()

    assert len(alerts) == 1

    alert = alerts["V001"]

    assert alert.vehicle_id == "V001"

    assert alert.risk_level == RiskLevel.LOW

    assert alert.alert_required is False


def test_world_pipeline_assesses_critical_alert():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="ONCOMING",
                speed=36.0,
                range=50.0,
                angle=0.0,
                heading=180.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    alerts = pipeline.assess_alerts()

    assert len(alerts) == 1

    alert = alerts["ONCOMING"]

    assert alert.vehicle_id == "ONCOMING"

    assert alert.risk_level == RiskLevel.CRITICAL

    assert alert.alert_required is True

    assert alert.alert_level.value == "CRITICAL"

def test_world_pipeline_assesses_alerts_from_existing_decisions():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="ONCOMING",
                speed=36.0,
                range=50.0,
                angle=0.0,
                heading=180.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    decisions = pipeline.assess_decisions()

    alerts = pipeline.assess_alerts(
        decisions=decisions
    )

    assert len(alerts) == 1

    alert = alerts["ONCOMING"]

    assert alert.vehicle_id == "ONCOMING"

    assert alert.risk_level == (
        RiskLevel.CRITICAL
    )

    assert alert.alert_level.value == "CRITICAL"

    assert alert.alert_required is True

def test_world_pipeline_removes_stale_vehicles():

    from datetime import datetime, timedelta

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    old_timestamp = (
        datetime.now() -
        timedelta(seconds=10)
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="STALE_001",
                timestamp=old_timestamp,
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry(
        stale_timeout=3.0
    )
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    assert world_model.vehicle_count() == 1
    assert pipeline.get_world_state().vehicle_count() == 1

    removed = pipeline.remove_stale_vehicles()

    assert removed == ["STALE_001"]

    assert registry.count() == 0
    assert world_model.vehicle_count() == 0
    assert pipeline.get_world_state().vehicle_count() == 0

def test_world_pipeline_assesses_decisions_from_existing_threats():

    ego = EgoVehicleState(
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="ONCOMING",
                speed=36.0,
                range=50.0,
                angle=0.0,
                heading=180.0
            )
        ]
    )

    tracker = VehicleTracker()
    registry = VehicleRegistry()
    world_model = WorldModel()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=tracker,
        registry=registry,
        world_model=world_model,
        ego=ego
    )

    pipeline.process_messages()

    threats = pipeline.assess_threats()

    decisions = pipeline.assess_decisions(
        threats=threats
    )

    assert len(decisions) == 1

    decision = decisions["ONCOMING"]

    assert decision.vehicle_id == "ONCOMING"

    assert decision.deterministic_risk == (
        RiskLevel.CRITICAL
    )

    assert decision.final_risk == (
        RiskLevel.CRITICAL
    )