from simulation.scenarios import (
    create_front_vehicle_scenario,
    create_rear_vehicle_scenario,
    create_oncoming_vehicle_scenario,
    create_crossing_vehicle_scenario,
    create_multiple_vehicle_scenario
)


def test_front_vehicle_scenario():

    scenario = create_front_vehicle_scenario()

    assert scenario.name == "front_vehicle"
    assert len(scenario.vehicles) == 1

    state = scenario.get_vehicle_states()[0]

    assert state.vehicle_id == "FRONT_001"
    assert state.position == (30.0, 0.0)
    assert state.velocity == (12.0, 0.0)
    assert state.heading == 0.0


def test_rear_vehicle_scenario():

    scenario = create_rear_vehicle_scenario()

    assert scenario.name == "rear_vehicle"
    assert len(scenario.vehicles) == 1

    state = scenario.get_vehicle_states()[0]

    assert state.vehicle_id == "REAR_001"
    assert state.position == (-30.0, 0.0)
    assert state.velocity == (12.0, 0.0)
    assert state.heading == 0.0


def test_oncoming_vehicle_scenario():

    scenario = create_oncoming_vehicle_scenario()

    state = scenario.get_vehicle_states()[0]

    assert state.vehicle_id == "ONCOMING_001"
    assert state.position == (50.0, 0.0)
    assert state.velocity == (-10.0, 0.0)
    assert state.heading == 180.0


def test_crossing_vehicle_scenario():

    scenario = create_crossing_vehicle_scenario()

    state = scenario.get_vehicle_states()[0]

    assert state.vehicle_id == "CROSSING_001"
    assert state.position == (20.0, 20.0)
    assert state.velocity == (0.0, -10.0)
    assert state.heading == 270.0


def test_multiple_vehicle_scenario():

    scenario = create_multiple_vehicle_scenario()

    assert scenario.name == "multiple_vehicles"
    assert len(scenario.vehicles) == 4

    states = scenario.get_vehicle_states()

    vehicle_ids = {
        state.vehicle_id
        for state in states
    }

    assert vehicle_ids == {
        "MULTI_FRONT",
        "MULTI_REAR",
        "MULTI_LEFT",
        "MULTI_ONCOMING"
    }


def test_scenario_simulation():

    scenario = create_front_vehicle_scenario()

    states = scenario.simulate(2.0)

    assert len(states) == 1

    state = states[0]

    assert state.position == (54.0, 0.0)
    assert state.velocity == (12.0, 0.0)
    assert state.speed == 43.2

def test_scenario_simulation_advances_from_updated_state():

    scenario = create_front_vehicle_scenario()

    first_states = scenario.simulate(2.0)

    assert first_states[0].position == (
        54.0,
        0.0
    )

    second_states = scenario.simulate(2.0)

    assert second_states[0].position == (
        78.0,
        0.0
    )

    assert scenario.vehicles[0].position == (
        78.0,
        0.0
    )

def test_front_vehicle_moves_away_from_ego():

    scenario = create_front_vehicle_scenario()

    states = scenario.simulate(2.0)

    state = states[0]

    assert state.position == (54.0, 0.0)
    assert state.position[0] > 0.0


def test_rear_vehicle_moves_towards_ego():

    scenario = create_rear_vehicle_scenario()

    states = scenario.simulate(2.0)

    state = states[0]

    assert state.position == (-6.0, 0.0)
    assert state.position[0] < 0.0


def test_oncoming_vehicle_moves_towards_ego():

    scenario = create_oncoming_vehicle_scenario()

    states = scenario.simulate(2.0)

    state = states[0]

    assert state.position == (30.0, 0.0)
    assert state.position[0] > 0.0


def test_crossing_vehicle_moves_across_ego_path():

    scenario = create_crossing_vehicle_scenario()

    states = scenario.simulate(2.0)

    state = states[0]

    assert state.position == (20.0, 0.0)
    assert state.position[0] > 0.0
    assert state.position[1] == 0.0


def test_multiple_vehicle_scenario_advances_all_vehicles():

    scenario = create_multiple_vehicle_scenario()

    states = scenario.simulate(2.0)

    positions = {
        state.vehicle_id: state.position
        for state in states
    }

    assert positions["MULTI_FRONT"] == (54.0, 0.0)
    assert positions["MULTI_REAR"] == (-4.0, 0.0)
    assert positions["MULTI_LEFT"] == (10.0, 5.0)
    assert positions["MULTI_ONCOMING"] == (30.0, 10.0)