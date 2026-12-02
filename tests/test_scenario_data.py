from pathlib import Path

import pytest

from simulation.scenario_data import ScenarioDataset, REQUIRED_COLUMNS


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios"
SCENARIOS = {
    "highway.csv": 31,
    "intersection.csv": 29,
    "traffic_signal.csv": 35,
    "city_road.csv": 29,
}


@pytest.mark.parametrize("filename,expected_vehicle_count", SCENARIOS.items())
def test_dense_scenario_has_many_vehicles(filename, expected_vehicle_count):
    dataset = ScenarioDataset(DATA_DIR / filename)

    assert dataset.vehicle_count == expected_vehicle_count
    assert dataset.vehicle_count >= 20
    assert len(dataset.timestamps) == 61
    assert dataset.duration == pytest.approx(30.0)


@pytest.mark.parametrize("filename", SCENARIOS)
def test_scenario_frames_are_complete_and_consistent(filename):
    dataset = ScenarioDataset(DATA_DIR / filename)

    assert dataset.timestamps == sorted(dataset.timestamps)
    assert dataset.timestamps[0] == pytest.approx(0.0)

    first = dataset.get_first_frame()
    assert len(first) == dataset.vehicle_count
    assert {obs.vehicle_id for obs in first} == set(dataset.vehicle_ids)
    assert all(obs.scenario == dataset.scenario_name for obs in first)

    for obs in first:
        assert obs.vehicle_id
        assert len(obs.position) == 2
        assert len(obs.velocity) == 2
        assert 0.0 <= obs.heading < 360.0 or obs.heading == 360.0


def test_frame_is_defensive_copy():
    dataset = ScenarioDataset(DATA_DIR / "highway.csv")
    frame = dataset.get_first_frame()
    original_size = len(frame)

    frame.clear()

    assert len(dataset.get_first_frame()) == original_size


def test_next_timestamp():
    dataset = ScenarioDataset(DATA_DIR / "highway.csv")

    assert dataset.next_timestamp(0.0) == pytest.approx(0.5)
    assert dataset.next_timestamp(29.5) == pytest.approx(30.0)
    assert dataset.next_timestamp(30.0) is None
