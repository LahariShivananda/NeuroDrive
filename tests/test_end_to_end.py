from backend.perception.situation import (
    assess_vehicle_situation
)

from backend.risk.risk_engine import (
    RiskLevel,
    assess_vehicle_threat
)

from backend.perception.direction import (
    MotionRelation,
    RelativePosition
)

from backend.perception.heading import (
    HeadingRelation
)

from simulation.scenarios import (
    create_oncoming_vehicle_scenario
)

from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)

from backend.tracking.vehicle_tracker import (
    VehicleTracker
)

from backend.tracking.vehicle_registry import (
    VehicleRegistry
)

from backend.world.world_model import (
    WorldModel
)

from backend.world.world_pipeline import (
    WorldPipeline
)

from backend.runtime.runtime import (
    NeuroDriveRuntime
)


def test_oncoming_vehicle_end_to_end():

    scenario = create_oncoming_vehicle_scenario()

    vehicle = scenario.get_vehicle_states()[0]

    situation = assess_vehicle_situation(
        scenario.ego,
        vehicle
    )

    assert situation.relative_position == (
        RelativePosition.FRONT
    )

    assert situation.heading_relation == (
        HeadingRelation.ONCOMING
    )

    assert situation.motion_relation == (
        MotionRelation.ONCOMING
    )

    threat = assess_vehicle_threat(
        ego_state=vehicle.__class__(
            vehicle_id="EGO",
            position=(0.0, 0.0),
            velocity=scenario.ego.velocity
        ),
        vehicle_state=vehicle,
        time_horizon=3.0,
        interval=0.5
    )

    assert threat is not None

    assert threat.vehicle_id == "ONCOMING_001"

    assert threat.minimum_distance == 0.0

    assert threat.time_to_closest_approach == 2.5

    assert threat.risk_level == RiskLevel.CRITICAL

def test_oncoming_vehicle_v2v_pipeline_end_to_end():

    scenario = create_oncoming_vehicle_scenario()

    vehicle = scenario.vehicles[0]

    message = vehicle.to_vehicle_message(
        ego_heading=scenario.ego.heading
    )

    communication = SimulationCommunicationAdapter(
        [message]
    )

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(),
        world_model=WorldModel(),
        ego=scenario.ego
    )

    states = pipeline.process_messages(
        ego_heading=scenario.ego.heading
    )

    assert len(states) == 1

    state = states[0]

    assert state.vehicle_id == "ONCOMING_001"

    assert state.position == (
        50.0,
        0.0
    )

    assert state.velocity == (
        -10.0,
        0.0
    )

    decisions = pipeline.assess_decisions()

    decision = decisions["ONCOMING_001"]

    assert decision.deterministic_risk == (
        RiskLevel.CRITICAL
    )

    assert decision.final_risk == (
        RiskLevel.CRITICAL
    )

    alerts = pipeline.assess_alerts()

    alert = alerts["ONCOMING_001"]

    assert alert.risk_level == (
        RiskLevel.CRITICAL
    )

    assert alert.alert_level.value == "CRITICAL"

    assert alert.alert_required is True

def test_oncoming_vehicle_runtime_end_to_end():

    scenario = create_oncoming_vehicle_scenario()

    vehicle = scenario.vehicles[0]

    message = vehicle.to_vehicle_message(
        ego_heading=scenario.ego.heading
    )

    communication = SimulationCommunicationAdapter(
        [message]
    )

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(),
        world_model=WorldModel(),
        ego=scenario.ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
    )

    result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert len(result.updated_vehicles) == 1

    assert result.updated_vehicles[0].vehicle_id == (
        "ONCOMING_001"
    )

    assert result.updated_vehicles[0].position == (
        50.0,
        0.0
    )

    assert result.updated_vehicles[0].velocity == (
        -10.0,
        0.0
    )

    assert "ONCOMING_001" in result.situations
    assert "ONCOMING_001" in result.threats
    assert "ONCOMING_001" in result.decisions
    assert "ONCOMING_001" in result.alerts

    assert result.threats[
        "ONCOMING_001"
    ].risk_level == RiskLevel.CRITICAL

    assert result.decisions[
        "ONCOMING_001"
    ].final_risk == RiskLevel.CRITICAL

    assert result.alerts[
        "ONCOMING_001"
    ].alert_required is True

    assert result.alerts[
        "ONCOMING_001"
    ].alert_level.value == "CRITICAL"

def test_oncoming_vehicle_runtime_multiple_cycles():

    scenario = create_oncoming_vehicle_scenario()

    communication = SimulationCommunicationAdapter()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(),
        world_model=WorldModel(),
        ego=scenario.ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
    )

    # Cycle 1: initial position at 50 m.
    vehicle = scenario.vehicles[0]

    communication.add_message(
        vehicle.to_vehicle_message(
            ego_heading=scenario.ego.heading
        )
    )

    first_result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert first_result.updated_vehicles[0].position == (
        50.0,
        0.0
    )

    assert first_result.threats[
        "ONCOMING_001"
    ].risk_level == RiskLevel.CRITICAL

    # Advance simulation by 1 second.
    scenario.simulate(1.0)

    # Cycle 2: vehicle has moved from 50 m to 40 m.
    vehicle = scenario.vehicles[0]

    communication.add_message(
        vehicle.to_vehicle_message(
            ego_heading=scenario.ego.heading
        )
    )

    second_result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert second_result.updated_vehicles[0].position == (
        40.0,
        0.0
    )

    assert second_result.threats[
        "ONCOMING_001"
    ].risk_level == RiskLevel.CRITICAL

    assert second_result.decisions[
        "ONCOMING_001"
    ].final_risk == RiskLevel.CRITICAL

    assert second_result.alerts[
        "ONCOMING_001"
    ].alert_required is True

def test_multiple_vehicle_runtime_end_to_end():

    from simulation.scenarios import (
        create_multiple_vehicle_scenario
    )

    scenario = create_multiple_vehicle_scenario()

    communication = SimulationCommunicationAdapter()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(),
        world_model=WorldModel(),
        ego=scenario.ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
    )

    messages = [
        vehicle.to_vehicle_message(
            ego_heading=scenario.ego.heading
        )
        for vehicle in scenario.vehicles
    ]

    added_count = communication.add_scenario_messages(
        messages
    )

    assert added_count == 4

    result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert len(result.updated_vehicles) == 4

    expected_vehicle_ids = {
        "MULTI_FRONT",
        "MULTI_REAR",
        "MULTI_LEFT",
        "MULTI_ONCOMING"
    }

    assert set(result.situations.keys()) == (
        expected_vehicle_ids
    )

    assert set(result.threats.keys()) == (
        expected_vehicle_ids
    )

    assert set(result.decisions.keys()) == (
        expected_vehicle_ids
    )

    assert set(result.alerts.keys()) == (
        expected_vehicle_ids
    )

    assert result.situations[
        "MULTI_FRONT"
    ].relative_position == RelativePosition.FRONT

    assert result.situations[
        "MULTI_FRONT"
    ].motion_relation == MotionRelation.SAME_DIRECTION

    assert result.threats[
        "MULTI_FRONT"
    ].risk_level == RiskLevel.LOW

    assert result.situations[
        "MULTI_REAR"
    ].relative_position == RelativePosition.REAR

    assert result.situations[
        "MULTI_REAR"
    ].motion_relation == MotionRelation.SAME_DIRECTION

    assert result.threats[
        "MULTI_REAR"
    ].risk_level == RiskLevel.LOW

    assert result.situations[
        "MULTI_LEFT"
    ].relative_position == RelativePosition.FRONT_LEFT

    assert result.situations[
        "MULTI_LEFT"
    ].motion_relation == MotionRelation.CROSSING

    assert result.threats[
        "MULTI_LEFT"
    ].risk_level == RiskLevel.MEDIUM

    assert result.situations[
        "MULTI_ONCOMING"
    ].relative_position == RelativePosition.FRONT_LEFT

    assert result.situations[
        "MULTI_ONCOMING"
    ].heading_relation == HeadingRelation.ONCOMING

    assert result.situations[
        "MULTI_ONCOMING"
    ].motion_relation == MotionRelation.ONCOMING

    assert result.threats[
        "MULTI_ONCOMING"
    ].risk_level == RiskLevel.MEDIUM

    assert scenario.vehicles[0].vehicle_id == (
        "MULTI_FRONT"
    )

    assert result.updated_vehicles[0].position == (
        30.0,
        0.0
    )

    assert result.updated_vehicles[1].position == (
        -20.0,
        0.0
    )

    assert result.updated_vehicles[2].position == (
        10.0,
        15.0
    )

    assert result.updated_vehicles[3].position == (
        50.0,
        10.0
    )

def test_multiple_vehicle_runtime_multiple_cycles():

    from simulation.scenarios import (
        create_multiple_vehicle_scenario
    )

    scenario = create_multiple_vehicle_scenario()

    communication = SimulationCommunicationAdapter()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(),
        world_model=WorldModel(),
        ego=scenario.ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
    )

    # Cycle 1: inject the initial state of all vehicles.
    messages = [
        vehicle.to_vehicle_message(
            ego_heading=scenario.ego.heading
        )
        for vehicle in scenario.vehicles
    ]

    assert communication.add_scenario_messages(
        messages
    ) == 4

    first_result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert len(first_result.updated_vehicles) == 4

    first_positions = {
        state.vehicle_id: state.position
        for state in first_result.updated_vehicles
    }

    assert first_positions == {
        "MULTI_FRONT": (30.0, 0.0),
        "MULTI_REAR": (-20.0, 0.0),
        "MULTI_LEFT": (10.0, 15.0),
        "MULTI_ONCOMING": (50.0, 10.0)
    }

    # Advance the entire traffic scenario by 1 second.
    scenario.simulate(1.0)

    # Cycle 2: inject the updated state of all vehicles.
    messages = [
        vehicle.to_vehicle_message(
            ego_heading=scenario.ego.heading
        )
        for vehicle in scenario.vehicles
    ]

    assert communication.add_scenario_messages(
        messages
    ) == 4

    second_result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert len(second_result.updated_vehicles) == 4

    second_positions = {
        state.vehicle_id: state.position
        for state in second_result.updated_vehicles
    }

    assert second_positions == {
        "MULTI_FRONT": (42.0, 0.0),
        "MULTI_REAR": (-12.0, 0.0),
        "MULTI_LEFT": (10.0, 10.0),
        "MULTI_ONCOMING": (40.0, 10.0)
    }

    expected_vehicle_ids = {
        "MULTI_FRONT",
        "MULTI_REAR",
        "MULTI_LEFT",
        "MULTI_ONCOMING"
    }

    assert set(second_result.threats.keys()) == (
        expected_vehicle_ids
    )

    assert set(second_result.decisions.keys()) == (
        expected_vehicle_ids
    )

    assert set(second_result.alerts.keys()) == (
        expected_vehicle_ids
    )

def test_simulated_timestamp_propagates_through_runtime():

    from datetime import datetime, timedelta

    from simulation.scenarios import (
        create_oncoming_vehicle_scenario
    )

    scenario = create_oncoming_vehicle_scenario()

    communication = SimulationCommunicationAdapter()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(
            stale_timeout=3.0
        ),
        world_model=WorldModel(),
        ego=scenario.ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
    )

    timestamp_1 = datetime.now()

    vehicle = scenario.vehicles[0]

    message = vehicle.to_vehicle_message(
        ego_heading=scenario.ego.heading,
        timestamp=timestamp_1
    )

    communication.add_message(message)

    first_result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert first_result.updated_vehicles[0].timestamp == (
        timestamp_1
    )

    assert pipeline.tracking_pipeline.registry.last_seen(
        "ONCOMING_001"
    ) == timestamp_1

    timestamp_2 = timestamp_1 + timedelta(seconds=1)

    scenario.simulate(1.0)

    message = vehicle.to_vehicle_message(
        ego_heading=scenario.ego.heading,
        timestamp=timestamp_2
    )

    communication.add_message(message)

    second_result = runtime.process_cycle(
        ego_heading=scenario.ego.heading
    )

    assert second_result.updated_vehicles[0].timestamp == (
        timestamp_2
    )

    assert pipeline.tracking_pipeline.registry.last_seen(
        "ONCOMING_001"
    ) == timestamp_2