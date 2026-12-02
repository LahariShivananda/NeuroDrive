from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from backend.models.ego import EgoVehicleState
from simulation.scenario_data import ScenarioDataset
from simulation.scenarios import TrafficScenario
from simulation.vehicle_simulator import SimulatedVehicle


class DataDrivenScenario(TrafficScenario):
    """
    Replay a trajectory dataset through the existing NeuroDrive pipeline.

    The dataset is authoritative: vehicles are positioned from recorded
    trajectory observations rather than being advanced by the toy simulator.
    """

    def __init__(
        self,
        dataset_path: str | Path,
    ):
        self.dataset = ScenarioDataset(dataset_path)

        self._timestamps = self.dataset.timestamps
        self._frame_index = 0
        self._anchor_time = datetime.now()

        initial_frame = self.dataset.get_first_frame()
        ego_observation = self._get_ego(initial_frame)

        ego = self._build_ego(ego_observation)
        vehicles = self._build_vehicles(initial_frame)

        super().__init__(
            name=self.dataset.scenario_name.lower(),
            ego=ego,
            vehicles=vehicles,
        )

    @property
    def current_timestamp(self) -> float:
        return self._timestamps[self._frame_index]

    @property
    def message_timestamp(self) -> datetime:
        """
        Convert dataset-relative time into a real datetime timestamp.

        This keeps the existing VehicleRegistry timestamp validation intact
        while preserving the temporal ordering of the replay.
        """
        return self._anchor_time + timedelta(
            seconds=self.current_timestamp
        )

    @property
    def frame_index(self) -> int:
        return self._frame_index

    @property
    def frame_count(self) -> int:
        return len(self._timestamps)

    @property
    def finished(self) -> bool:
        return self._frame_index >= len(self._timestamps) - 1

    def advance_data(self) -> bool:
        """
        Advance to the next dataset frame.

        Returns True when a new frame was loaded.
        Returns False when the replay is already at its final frame.
        """

        if self.finished:
            return False

        self._frame_index += 1
        self._load_current_frame()
        return True

    def reset_data(self) -> None:
        """Reset the replay to the first dataset frame."""

        self._frame_index = 0
        self._anchor_time = datetime.now()
        self._load_current_frame()

    def _load_current_frame(self) -> None:
        frame = self.dataset.get_frame(
            self.current_timestamp
        )

        ego_observation = self._get_ego(frame)

        self.ego = self._build_ego(
            ego_observation
        )

        self.vehicles = self._build_vehicles(
            frame
        )

    @staticmethod
    def _get_ego(frame):
        ego_observations = [
            observation
            for observation in frame
            if observation.vehicle_id == "EGO"
        ]

        if len(ego_observations) != 1:
            raise ValueError(
                "Each dataset frame must contain exactly one EGO vehicle"
            )

        return ego_observations[0]

    @staticmethod
    def _build_ego(observation) -> EgoVehicleState:
        vx, vy = observation.velocity

        speed_ms = (
            vx ** 2 +
            vy ** 2
        ) ** 0.5

        return EgoVehicleState(
            position=observation.position,
            velocity=observation.velocity,
            speed=speed_ms * 3.6,
            heading=observation.heading,
        )

    @staticmethod
    def _build_vehicles(frame):
        return [
            SimulatedVehicle(
                vehicle_id=observation.vehicle_id,
                position=observation.position,
                velocity=observation.velocity,
                acceleration=observation.ax,
                heading=observation.heading,
                confidence=1.0,
            )
            for observation in frame
            if observation.vehicle_id != "EGO"
        ]


def create_data_driven_scenario(
    dataset_path: str | Path,
) -> DataDrivenScenario:
    """Create a data-driven replay scenario."""

    return DataDrivenScenario(
        dataset_path
    )