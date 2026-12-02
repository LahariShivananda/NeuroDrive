from backend.communication.simulation_adapter import (
    SimulationCommunicationAdapter
)

from backend.models.messages import VehicleMessage

from backend.tracking.tracking_pipeline import (
    TrackingPipeline
)

from backend.tracking.vehicle_registry import (
    VehicleRegistry
)

from backend.tracking.vehicle_tracker import (
    VehicleTracker
)

from datetime import datetime, timedelta

def test_tracking_pipeline_updates_registry():

    messages = [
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

    communication = SimulationCommunicationAdapter(
        messages
    )

    tracker = VehicleTracker()

    registry = VehicleRegistry()

    pipeline = TrackingPipeline(
        communication,
        tracker,
        registry
    )

    states = pipeline.process_messages()

    assert len(states) == 2

    assert registry.count() == 2

    assert registry.get("V001") is not None
    assert registry.get("V002") is not None


def test_tracking_pipeline_updates_existing_vehicle():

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

    pipeline = TrackingPipeline(
        communication,
        tracker,
        registry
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

    states = pipeline.process_messages()

    assert len(states) == 1

    assert registry.count() == 1

    vehicle = registry.get("V001")

    assert vehicle is not None
    assert vehicle.speed == 45.0
    assert vehicle.position == (20.0, 0.0)


def test_tracking_pipeline_uses_ego_heading():

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="V001",
                speed=36.0,
                heading=90.0
            )
        ]
    )

    tracker = VehicleTracker()

    registry = VehicleRegistry()

    pipeline = TrackingPipeline(
        communication,
        tracker,
        registry
    )

    states = pipeline.process_messages(
        ego_heading=90.0
    )

    assert len(states) == 1

    assert states[0].velocity == (
        10.0,
        0.0
    )


def test_tracking_pipeline_ignores_invalid_messages():

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="VALID",
                speed=36.0
            ),
            VehicleMessage(
                vehicle_id="",
                speed=50.0
            )
        ]
    )

    tracker = VehicleTracker()

    registry = VehicleRegistry()

    pipeline = TrackingPipeline(
        communication,
        tracker,
        registry
    )

    states = pipeline.process_messages()

    assert len(states) == 1

    assert states[0].vehicle_id == "VALID"

    assert registry.count() == 1


def test_tracking_pipeline_returns_registered_vehicles():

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

    pipeline = TrackingPipeline(
        communication,
        tracker,
        registry
    )

    pipeline.process_messages()

    vehicles = pipeline.get_nearby_vehicles()

    assert len(vehicles) == 2

    ids = {
        vehicle.vehicle_id
        for vehicle in vehicles
    }

    assert ids == {
        "V001",
        "V002"
    }

def test_tracking_pipeline_removes_stale_vehicles():

    base_time = datetime.now()

    communication = SimulationCommunicationAdapter(
        [
            VehicleMessage(
                vehicle_id="STALE_001",
                speed=36.0,
                timestamp=base_time
            )
        ]
    )

    tracker = VehicleTracker()

    registry = VehicleRegistry(
        stale_timeout=3.0
    )

    pipeline = TrackingPipeline(
        communication,
        tracker,
        registry
    )

    states = pipeline.process_messages()

    assert len(states) == 1
    assert registry.count() == 1

    # Make the registry's last-seen timestamp stale.
    registry._last_seen["STALE_001"] = (
        base_time - timedelta(seconds=5)
    )

    removed = pipeline.remove_stale_vehicles()

    assert removed == ["STALE_001"]
    assert registry.count() == 0
    assert pipeline.get_nearby_vehicles() == []