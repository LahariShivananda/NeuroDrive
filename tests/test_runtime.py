from unittest import result

import pytest

from backend.runtime.runtime import (
    NeuroDriveRuntime,
    RuntimeCycleResult
)


def test_runtime_cycle_result_stores_pipeline_outputs():

    result = RuntimeCycleResult(
        updated_vehicles=[],
        removed_vehicles=[],
        situations={},
        threats={},
        decisions={},
        alerts={}
    )

    assert result.updated_vehicles == []
    assert result.removed_vehicles == []
    assert result.situations == {}
    assert result.threats == {}
    assert result.decisions == {}
    assert result.alerts == {}


def test_runtime_requires_world_pipeline():

    with pytest.raises(ValueError):

        NeuroDriveRuntime(
            world_pipeline=None
        )


def test_runtime_stores_world_pipeline():

    world_pipeline = object()

    runtime = NeuroDriveRuntime(
        world_pipeline=world_pipeline
    )

    assert runtime.world_pipeline is world_pipeline

from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)
from backend.models.ego import EgoVehicleState
from backend.models.messages import VehicleMessage
from backend.risk.risk_engine import RiskLevel
from backend.tracking.vehicle_registry import VehicleRegistry
from backend.tracking.vehicle_tracker import VehicleTracker
from backend.world.world_model import WorldModel
from backend.world.world_pipeline import WorldPipeline


def test_runtime_processes_complete_v2v_cycle():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="ONCOMING_001",
                speed=36.0,
                range=50.0,
                angle=0.0,
                heading=180.0
            )
        ]
    )

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(),
        world_model=WorldModel(),
        ego=ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
    )

    result = runtime.process_cycle(
        ego_heading=ego.heading
    )

    assert len(result.updated_vehicles) == 1

    assert "ONCOMING_001" in result.situations
    assert "ONCOMING_001" in result.threats
    assert "ONCOMING_001" in result.decisions
    assert "ONCOMING_001" in result.alerts

    assert (
        result.decisions["ONCOMING_001"].final_risk
        == RiskLevel.CRITICAL
    )

    assert (
        result.alerts["ONCOMING_001"].risk_level
        == RiskLevel.CRITICAL
    )

    assert (
        result.alerts["ONCOMING_001"].alert_required
        is True
    )

def test_runtime_processes_multiple_cycles_for_same_vehicle():

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter()

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(),
        world_model=WorldModel(),
        ego=ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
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

    first_result = runtime.process_cycle(
        ego_heading=ego.heading
    )

    assert len(first_result.updated_vehicles) == 1
    assert first_result.updated_vehicles[0].position == (
        30.0,
        0.0
    )

    communication.add_message(
        VehicleMessage(
            vehicle_id="V001",
            speed=45.0,
            range=20.0,
            angle=0.0,
            heading=0.0
        )
    )

    second_result = runtime.process_cycle(
        ego_heading=ego.heading
    )

    assert len(second_result.updated_vehicles) == 1
    assert second_result.updated_vehicles[0].position == (
        20.0,
        0.0
    )

    assert len(
        second_result.situations
    ) == 1

    assert (
        second_result.situations["V001"].motion_relation.value
        == "APPROACHING"
    )

    world_state = pipeline.get_world_state()

    assert world_state.vehicle_count() == 1

    vehicle = world_state.get_vehicle("V001")

    assert vehicle is not None
    assert vehicle.position == (
        20.0,
        0.0
    )

def test_runtime_removes_stale_vehicles_before_assessment():

    from datetime import datetime, timedelta

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="STALE_001",
                timestamp=datetime.now() - timedelta(seconds=10),
                speed=36.0,
                range=30.0,
                angle=0.0,
                heading=0.0
            )
        ]
    )

    pipeline = WorldPipeline(
        communication=communication,
        tracker=VehicleTracker(),
        registry=VehicleRegistry(stale_timeout=3.0),
        world_model=WorldModel(),
        ego=ego
    )

    runtime = NeuroDriveRuntime(
        world_pipeline=pipeline
    )

    result = runtime.process_cycle(
        ego_heading=ego.heading
    )

    assert len(result.updated_vehicles) == 1
    assert result.updated_vehicles[0].vehicle_id == "STALE_001"
    assert result.removed_vehicles == [
        "STALE_001"
    ]

    assert result.situations == {}
    assert result.threats == {}
    assert result.decisions == {}
    assert result.alerts == {}

    assert pipeline.get_world_state().vehicle_count() == 0
    assert pipeline.world_model.vehicle_count() == 0