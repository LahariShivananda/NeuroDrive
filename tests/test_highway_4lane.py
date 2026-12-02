import csv
from collections import defaultdict
from pathlib import Path

DATASET = Path("data/scenarios/highway.csv")


def _frames():
    frames = defaultdict(list)
    with DATASET.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            frames[float(row["timestamp"])].append(row)
    return frames


def test_highway_has_two_lanes_per_direction():
    frames = _frames()
    assert len(frames) == 61
    vehicle_ids = {
        row["vehicle_id"]
        for rows in frames.values()
        for row in rows
    }
    assert len(vehicle_ids) == 31
    assert "EGO" in vehicle_ids

    first = frames[0.0]
    assert {float(row["y"]) for row in first if row["vehicle_id"] != "EGO"} == {
        -7.0, -3.5, 10.5, 14.0
    }


def test_opposite_carriageway_is_physically_separated():
    frames = _frames()
    for timestamp, rows in frames.items():
        ego = next(row for row in rows if row["vehicle_id"] == "EGO")
        ego_y = float(ego["y"])

        opposite = [
            row for row in rows
            if row["vehicle_id"] != "EGO"
            and row["intent"] == "through"
            and float(row["y"]) > 0
            and float(row["heading"]) == 180.0
        ]

        assert opposite
        assert all(abs(float(row["y"]) - ego_y) >= 14.0 for row in opposite)


def test_wrong_way_vehicle_enters_ego_carriageway():
    frames = _frames()

    before = next(row for row in frames[14.5] if row["vehicle_id"] == "H30")
    after = next(row for row in frames[15.0] if row["vehicle_id"] == "H30")

    assert float(before["y"]) == 14.0
    assert float(before["heading"]) == 0.0

    assert float(after["y"]) == -3.5
    assert float(after["heading"]) == 180.0
    assert after["intent"] == "wrong_way"


def test_normal_opposite_lane_traffic_never_becomes_wrong_way():
    frames = _frames()
    for rows in frames.values():
        for row in rows:
            if row["vehicle_id"] == "H30":
                continue
            if float(row["y"]) > 0:
                assert float(row["heading"]) == 180.0
                assert row["intent"] == "through"
