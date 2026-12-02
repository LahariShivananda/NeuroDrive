import csv
from collections import defaultdict
from pathlib import Path

DATASET = Path("data/scenarios/city_road.csv")


def _frames():
    frames = defaultdict(list)
    with DATASET.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            frames[float(row["timestamp"])].append(row)
    return frames


def test_city_road_has_two_widely_spaced_side_road_junctions():
    frames = _frames()
    side_points = {}
    for vehicle_id in ("C18", "C19", "C20", "C21"):
        merged = next(
            row for timestamp in sorted(frames)
            for row in frames[timestamp]
            if row["vehicle_id"] == vehicle_id and row["intent"] == "merged"
        )
        side_points[vehicle_id] = float(merged["x"])

    assert side_points["C18"] == 200.0
    assert side_points["C20"] == 200.0
    assert side_points["C19"] == 360.0
    assert side_points["C21"] == 360.0
    assert side_points["C19"] - side_points["C18"] == 160.0


def test_ego_crosses_first_junction_after_15_seconds_and_second_near_30():
    frames = _frames()
    ego_positions = {
        timestamp: float(next(row for row in rows if row["vehicle_id"] == "EGO")["x"])
        for timestamp, rows in frames.items()
    }
    first_cross = next(t for t in sorted(ego_positions) if ego_positions[t] >= 200.0)
    second_cross = next(t for t in sorted(ego_positions) if ego_positions[t] >= 360.0)
    assert first_cross == 17.0
    assert second_cross == 30.0


def test_side_road_vehicles_wait_then_merge_with_clear_gaps():
    frames = _frames()
    merge_times = {"C18": 15.0, "C20": 22.0, "C19": 24.0, "C21": 25.0}
    junctions = {"C18": 200.0, "C20": 200.0, "C19": 360.0, "C21": 360.0}

    for vehicle_id, merge_time in merge_times.items():
        intents = [
            row["intent"]
            for timestamp in sorted(frames)
            for row in frames[timestamp]
            if row["vehicle_id"] == vehicle_id
        ]
        assert "approach" in intents
        assert "waiting_gap" in intents
        assert "merged" in intents

        merged_row = next(
            row for row in frames[merge_time]
            if row["vehicle_id"] == vehicle_id
        )
        assert float(merged_row["x"]) == junctions[vehicle_id]
        assert float(merged_row["y"]) == -3.5
        assert float(merged_row["vx"]) >= 12.5

        gaps = [
            abs(float(row["x"]) - junctions[vehicle_id])
            for row in frames[merge_time]
            if row["vehicle_id"] not in ("EGO", vehicle_id)
            and row["lane"] == "-1"
            and row["intent"] == "through"
        ]
        assert gaps
        assert min(gaps) >= 20.0
