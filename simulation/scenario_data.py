from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import csv


REQUIRED_COLUMNS = {
    "timestamp",
    "vehicle_id",
    "x",
    "y",
    "vx",
    "vy",
    "ax",
    "heading",
    "lane",
    "vehicle_type",
    "intent",
    "signal_state",
    "scenario",
}


@dataclass(frozen=True)
class VehicleObservation:
    timestamp: float
    vehicle_id: str
    x: float
    y: float
    vx: float
    vy: float
    ax: float
    heading: float
    lane: str
    vehicle_type: str
    intent: str
    signal_state: str
    scenario: str

    @property
    def position(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def velocity(self) -> tuple[float, float]:
        return (self.vx, self.vy)


class ScenarioDataset:
    """Read-only time-series scenario data for deterministic replay."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Scenario dataset not found: {self.path}")

        with self.path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or [])
            missing = REQUIRED_COLUMNS - columns
            if missing:
                raise ValueError(
                    f"Scenario dataset is missing columns: {sorted(missing)}"
                )

            self._observations: List[VehicleObservation] = []
            for row in reader:
                self._observations.append(
                    VehicleObservation(
                        timestamp=float(row["timestamp"]),
                        vehicle_id=row["vehicle_id"],
                        x=float(row["x"]),
                        y=float(row["y"]),
                        vx=float(row["vx"]),
                        vy=float(row["vy"]),
                        ax=float(row["ax"]),
                        heading=float(row["heading"]),
                        lane=row["lane"],
                        vehicle_type=row["vehicle_type"],
                        intent=row["intent"],
                        signal_state=row["signal_state"],
                        scenario=row["scenario"],
                    )
                )

        if not self._observations:
            raise ValueError("Scenario dataset is empty")

        self._timestamps = sorted({obs.timestamp for obs in self._observations})
        self._frames: Dict[float, List[VehicleObservation]] = {
            timestamp: [] for timestamp in self._timestamps
        }
        for observation in self._observations:
            self._frames[observation.timestamp].append(observation)

    @property
    def timestamps(self) -> List[float]:
        return list(self._timestamps)

    @property
    def duration(self) -> float:
        return self._timestamps[-1] - self._timestamps[0]

    @property
    def vehicle_ids(self) -> List[str]:
        return sorted({obs.vehicle_id for obs in self._observations})

    @property
    def vehicle_count(self) -> int:
        return len(self.vehicle_ids)

    @property
    def scenario_name(self) -> str:
        return self._observations[0].scenario

    def get_frame(self, timestamp: float) -> List[VehicleObservation]:
        """Return a defensive copy of the exact requested frame."""
        return list(self._frames.get(float(timestamp), []))

    def get_first_frame(self) -> List[VehicleObservation]:
        return self.get_frame(self._timestamps[0])

    def get_last_frame(self) -> List[VehicleObservation]:
        return self.get_frame(self._timestamps[-1])

    def next_timestamp(self, timestamp: float) -> Optional[float]:
        for candidate in self._timestamps:
            if candidate > timestamp:
                return candidate
        return None

    def observations_for_vehicle(self, vehicle_id: str) -> List[VehicleObservation]:
        return [
            obs for obs in self._observations if obs.vehicle_id == vehicle_id
        ]
