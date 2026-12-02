from backend.models.ego import (
    EgoVehicleState
)

from backend.models.vehicle import (
    VehicleState
)

from backend.perception.direction import (
    MotionRelation
)

from backend.perception.perception_pipeline import (
    PerceptionPipeline
)

from backend.world.world_model import (
    WorldModel
)

from backend.world.world_state import (
    WorldState
)


def test_perception_pipeline_assesses_current_world():

    world_model = WorldModel()

    world_state = WorldState(
        ego=EgoVehicleState(
            speed=36.0,
            heading=0.0
        )
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=36.0,
        velocity=(10.0, 0.0),
        heading=0.0
    )

    world_model.update_vehicle(
        vehicle
    )

    world_state.update_vehicle(
        vehicle
    )

    pipeline = PerceptionPipeline(
        world_model
    )

    situations = pipeline.assess(
        world_state
    )

    assert len(situations) == 1

    assert situations["V001"].vehicle_id == (
        "V001"
    )


def test_perception_pipeline_uses_history():

    world_model = WorldModel()

    world_state = WorldState(
        ego=EgoVehicleState(
            speed=36.0,
            heading=0.0
        )
    )

    previous = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        speed=36.0,
        velocity=(10.0, 0.0),
        heading=0.0
    )

    current = VehicleState(
        vehicle_id="V001",
        position=(20.0, 0.0),
        speed=36.0,
        velocity=(10.0, 0.0),
        heading=0.0
    )

    world_model.update_vehicle(
        previous
    )

    world_model.update_vehicle(
        current
    )

    world_state.update_vehicle(
        current
    )

    pipeline = PerceptionPipeline(
        world_model
    )

    situations = pipeline.assess(
        world_state
    )

    assert situations["V001"].motion_relation == (
        MotionRelation.APPROACHING
    )


def test_perception_pipeline_handles_multiple_vehicles():

    world_model = WorldModel()

    world_state = WorldState(
        ego=EgoVehicleState(
            speed=36.0,
            heading=0.0
        )
    )

    vehicles = [
        VehicleState(
            vehicle_id="V001",
            position=(30.0, 0.0),
            speed=36.0,
            velocity=(10.0, 0.0),
            heading=0.0
        ),
        VehicleState(
            vehicle_id="V002",
            position=(40.0, 0.0),
            speed=36.0,
            velocity=(-10.0, 0.0),
            heading=180.0
        )
    ]

    for vehicle in vehicles:

        world_model.update_vehicle(
            vehicle
        )

        world_state.update_vehicle(
            vehicle
        )

    pipeline = PerceptionPipeline(
        world_model
    )

    situations = pipeline.assess(
        world_state
    )

    assert len(situations) == 2

    assert situations["V001"].motion_relation == (
        MotionRelation.SAME_DIRECTION
    )

    assert situations["V002"].motion_relation == (
        MotionRelation.ONCOMING
    )


def test_perception_pipeline_handles_empty_world():

    world_model = WorldModel()

    world_state = WorldState(
        ego=EgoVehicleState()
    )

    pipeline = PerceptionPipeline(
        world_model
    )

    situations = pipeline.assess(
        world_state
    )

    assert situations == {}