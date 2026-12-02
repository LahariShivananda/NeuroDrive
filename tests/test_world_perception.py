from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from backend.perception.direction import (
    MotionRelation,
    RelativePosition
)

from backend.perception.heading import (
    HeadingRelation
)

from backend.perception.world_perception import (
    WorldPerception
)

from backend.world.world_state import (
    WorldState
)

from backend.world.world_model import (
    WorldModel
)

def test_world_perception_assesses_vehicle():

    world = WorldState(
        ego=EgoVehicleState(
            speed=36.0,
            heading=0.0
        )
    )

    world.update_vehicle(
        VehicleState(
            vehicle_id="V001",
            position=(30.0, 0.0),
            speed=36.0,
            velocity=(10.0, 0.0),
            heading=0.0
        )
    )

    perception = WorldPerception()

    situations = perception.assess(
        world
    )

    assert len(situations) == 1

    situation = situations["V001"]

    assert situation.vehicle_id == "V001"

    assert situation.relative_position == (
        RelativePosition.FRONT
    )

    assert situation.heading_relation == (
        HeadingRelation.SAME_DIRECTION
    )


def test_world_perception_assesses_multiple_vehicles():

    world = WorldState(
        ego=EgoVehicleState(
            speed=36.0,
            heading=0.0
        )
    )

    world.update_vehicle(
        VehicleState(
            vehicle_id="V001",
            position=(30.0, 0.0),
            speed=36.0,
            velocity=(10.0, 0.0),
            heading=0.0
        )
    )

    world.update_vehicle(
        VehicleState(
            vehicle_id="V002",
            position=(40.0, 0.0),
            speed=36.0,
            velocity=(-10.0, 0.0),
            heading=180.0
        )
    )

    world.update_vehicle(
        VehicleState(
            vehicle_id="V003",
            position=(10.0, 20.0),
            speed=20.0,
            velocity=(0.0, -5.0),
            heading=270.0
        )
    )

    perception = WorldPerception()

    situations = perception.assess(
        world
    )

    assert len(situations) == 3

    assert situations["V001"].motion_relation == (
        MotionRelation.SAME_DIRECTION
    )

    assert situations["V002"].motion_relation == (
        MotionRelation.ONCOMING
    )

    assert situations["V003"].motion_relation == (
        MotionRelation.CROSSING
    )


def test_world_perception_handles_empty_world():

    world = WorldState(
        ego=EgoVehicleState()
    )

    perception = WorldPerception()

    situations = perception.assess(
        world
    )

    assert situations == {}


def test_world_perception_preserves_vehicle_identity():

    world = WorldState(
        ego=EgoVehicleState()
    )

    world.update_vehicle(
        VehicleState(
            vehicle_id="VEHICLE_A",
            position=(20.0, 0.0),
            speed=30.0,
            heading=0.0
        )
    )

    perception = WorldPerception()

    situations = perception.assess(
        world
    )

    assert "VEHICLE_A" in situations

    assert situations["VEHICLE_A"].vehicle_id == (
        "VEHICLE_A"
    )

def test_world_perception_uses_previous_state():

    ego = EgoVehicleState(
        speed=36.0,
        heading=0.0
    )

    world_state = WorldState(
        ego=ego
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

    world_model = WorldModel()

    world_model.update_vehicle(previous)
    world_model.update_vehicle(current)

    world_state.update_vehicle(current)

    perception = WorldPerception(
        world_model=world_model
    )

    situations = perception.assess(
        world_state
    )

    assert situations["V001"].motion_relation == (
        MotionRelation.APPROACHING
    )


def test_world_perception_without_history():

    world_state = WorldState(
        ego=EgoVehicleState(
            speed=36.0,
            heading=0.0
        )
    )

    world_state.update_vehicle(
        VehicleState(
            vehicle_id="V001",
            position=(20.0, 0.0),
            speed=36.0,
            velocity=(10.0, 0.0),
            heading=0.0
        )
    )

    perception = WorldPerception()

    situations = perception.assess(
        world_state
    )

    assert situations["V001"].motion_relation == (
        MotionRelation.SAME_DIRECTION
    )


def test_world_perception_uses_latest_history():

    ego = EgoVehicleState(
        speed=36.0,
        heading=0.0
    )

    world_state = WorldState(
        ego=ego
    )

    world_model = WorldModel()

    state1 = VehicleState(
        vehicle_id="V001",
        position=(40.0, 0.0),
        speed=36.0,
        velocity=(10.0, 0.0),
        heading=0.0
    )

    state2 = VehicleState(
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

    world_model.update_vehicle(state1)
    world_model.update_vehicle(state2)
    world_model.update_vehicle(current)

    world_state.update_vehicle(current)

    perception = WorldPerception(
        world_model=world_model
    )

    situations = perception.assess(
        world_state
    )

    assert situations["V001"].motion_relation == (
        MotionRelation.APPROACHING
    )