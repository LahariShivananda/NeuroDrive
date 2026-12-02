from dataclasses import dataclass
from typing import List

from backend.models.ego import EgoVehicleState
from backend.models.vehicle import VehicleState

from simulation.vehicle_simulator import (
    SimulatedVehicle,
    VehicleSimulator
)


@dataclass
class TrafficScenario:
    """
    Represents a complete simulated traffic situation.

    A scenario contains the ego vehicle and one or more
    surrounding vehicles.
    """

    name: str
    ego: EgoVehicleState
    vehicles: List[SimulatedVehicle]

    def get_vehicle_states(self) -> List[VehicleState]:
        """
        Convert all simulated vehicles into VehicleState objects.
        """

        return [
            vehicle.to_vehicle_state()
            for vehicle in self.vehicles
        ]

    def simulate(
        self,
        time_ahead: float
    ) -> List[VehicleState]:
        """
        Advance every surrounding vehicle by the
        requested amount of time.
        """

        updated_vehicles = []

        for vehicle in self.vehicles:

            simulator = VehicleSimulator(
                vehicle
            )

            state = simulator.step(
                time_ahead
            )

            updated_vehicles.append(
                state
            )

            velocity = (
                state.velocity
                if state.velocity is not None
                else (0.0, 0.0)
            )

            vehicle.position = state.position
            vehicle.velocity = velocity
            vehicle.heading = (
                state.heading
                if state.heading is not None
                else vehicle.heading
            )

        return updated_vehicles


def create_front_vehicle_scenario() -> TrafficScenario:
    """
    Scenario:
        One vehicle is ahead of ego and moving
        in the same direction.
    """

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = SimulatedVehicle(
        vehicle_id="FRONT_001",
        position=(30.0, 0.0),
        velocity=(12.0, 0.0),
        heading=0.0
    )

    return TrafficScenario(
        name="front_vehicle",
        ego=ego,
        vehicles=[vehicle]
    )


def create_rear_vehicle_scenario() -> TrafficScenario:
    """
    Scenario:
        One vehicle is behind ego and moving
        in the same direction.
    """

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = SimulatedVehicle(
        vehicle_id="REAR_001",
        position=(-30.0, 0.0),
        velocity=(12.0, 0.0),
        heading=0.0
    )

    return TrafficScenario(
        name="rear_vehicle",
        ego=ego,
        vehicles=[vehicle]
    )


def create_oncoming_vehicle_scenario() -> TrafficScenario:
    """
    Scenario:
        One vehicle is ahead of ego but moving
        in the opposite direction.
    """

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = SimulatedVehicle(
        vehicle_id="ONCOMING_001",
        position=(50.0, 0.0),
        velocity=(-10.0, 0.0),
        heading=180.0
    )

    return TrafficScenario(
        name="oncoming_vehicle",
        ego=ego,
        vehicles=[vehicle]
    )


def create_crossing_vehicle_scenario() -> TrafficScenario:
    """
    Scenario:
        One vehicle crosses the ego vehicle's path.
    """

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicle = SimulatedVehicle(
        vehicle_id="CROSSING_001",
        position=(20.0, 20.0),
        velocity=(0.0, -10.0),
        heading=270.0
    )

    return TrafficScenario(
        name="crossing_vehicle",
        ego=ego,
        vehicles=[vehicle]
    )


def create_multiple_vehicle_scenario() -> TrafficScenario:
    """
    Scenario:
        Multiple vehicles surround the ego vehicle.
    """

    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0
    )

    vehicles = [

        SimulatedVehicle(
            vehicle_id="MULTI_FRONT",
            position=(30.0, 0.0),
            velocity=(12.0, 0.0),
            heading=0.0
        ),

        SimulatedVehicle(
            vehicle_id="MULTI_REAR",
            position=(-20.0, 0.0),
            velocity=(8.0, 0.0),
            heading=0.0
        ),

        SimulatedVehicle(
            vehicle_id="MULTI_LEFT",
            position=(10.0, 15.0),
            velocity=(0.0, -5.0),
            heading=270.0
        ),

        SimulatedVehicle(
            vehicle_id="MULTI_ONCOMING",
            position=(50.0, 10.0),
            velocity=(-10.0, 0.0),
            heading=180.0
        )
    ]

    return TrafficScenario(
        name="multiple_vehicles",
        ego=ego,
        vehicles=vehicles
    )