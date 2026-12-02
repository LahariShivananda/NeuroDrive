from collections import defaultdict

from backend.models.ego import EgoVehicleState
from backend.risk.risk_engine import RiskLevel
from ml.dataset import (
    generate_front_vehicle,
    generate_rear_vehicle,
    generate_oncoming_vehicle,
    generate_crossing_vehicle,
    calculate_dataset_label,
)


def test_geometry_risk_space():
    ego = EgoVehicleState(
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        speed=36.0,
        heading=0.0,
        acceleration=0.0
    )

    geometries = {
        "front": lambda distance, speed, acceleration:
            generate_front_vehicle(
                vehicle_id="TEST",
                distance=distance,
                speed=speed,
                acceleration=acceleration
            ),

        "rear": lambda distance, speed, acceleration:
            generate_rear_vehicle(
                vehicle_id="TEST",
                distance=distance,
                speed=speed,
                acceleration=acceleration
            ),

        "oncoming": lambda distance, speed, acceleration:
            generate_oncoming_vehicle(
                vehicle_id="TEST",
                distance=distance,
                speed=speed,
                acceleration=acceleration
            ),

        "crossing": lambda distance, speed, acceleration:
            generate_crossing_vehicle(
                vehicle_id="TEST",
                x_distance=distance,
                y_distance=distance,
                speed=speed,
                acceleration=acceleration
            ),
    }

    distances = [2.0, 5.0, 10.0, 20.0, 40.0, 50.0]
    speeds = [2.0, 5.0, 10.0, 15.0, 20.0]
    accelerations = [-4.0, -2.0, 0.0, 2.0]

    coverage = defaultdict(set)

    for geometry, generator in geometries.items():

        for distance in distances:
            for speed in speeds:
                for acceleration in accelerations:

                    vehicle = generator(
                        distance,
                        speed,
                        acceleration
                    )

                    label = calculate_dataset_label(
                        ego=ego,
                        vehicle=vehicle
                    )

                    coverage[geometry].add(label)

    print("\nGeometry → Available Risk Classes:")

    for geometry in geometries:
        available = sorted(
            label.value
            for label in coverage[geometry]
        )

        print(f"{geometry:10s}: {available}")

    for geometry in geometries:
        assert len(coverage[geometry]) >= 3