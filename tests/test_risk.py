import pytest

from backend.prediction.trajectory import PredictedPosition
from backend.risk.risk_engine import (
    RiskLevel,
    calculate_distance,
    evaluate_risk,
    detect_conflict
)
from backend.models.vehicle import VehicleState
from backend.risk.risk_engine import (
    assess_vehicle_threat,
    assess_all_threats,
    get_primary_threat
)

def test_calculate_distance():

    distance = calculate_distance(
        (0.0, 0.0),
        (3.0, 4.0)
    )

    assert distance == 5.0


def test_low_risk():

    result = evaluate_risk(
        minimum_distance=30.0,
        time_to_conflict=5.0
    )

    assert result == RiskLevel.LOW


def test_medium_risk():

    result = evaluate_risk(
        minimum_distance=10.0,
        time_to_conflict=4.0
    )

    assert result == RiskLevel.MEDIUM


def test_high_risk():

    result = evaluate_risk(
        minimum_distance=5.0,
        time_to_conflict=2.5
    )

    assert result == RiskLevel.HIGH


def test_critical_risk():

    result = evaluate_risk(
        minimum_distance=2.0,
        time_to_conflict=1.0
    )

    assert result == RiskLevel.CRITICAL


def test_detect_conflict():

    ego = [
        PredictedPosition(
            timestamp=1.0,
            position=(10.0, 0.0)
        ),
        PredictedPosition(
            timestamp=2.0,
            position=(20.0, 0.0)
        ),
        PredictedPosition(
            timestamp=3.0,
            position=(30.0, 0.0)
        )
    ]

    vehicle = [
        PredictedPosition(
            timestamp=1.0,
            position=(10.0, 10.0)
        ),
        PredictedPosition(
            timestamp=2.0,
            position=(20.0, 5.0)
        ),
        PredictedPosition(
            timestamp=3.0,
            position=(30.0, 20.0)
        )
    ]

    result = detect_conflict(
        ego,
        vehicle
    )

    assert result.minimum_distance == 5.0
    assert result.time_to_closest_approach == 2.0
    assert result.risk_level == RiskLevel.HIGH


def test_empty_ego_trajectory():

    vehicle = [
        PredictedPosition(
            timestamp=1.0,
            position=(10.0, 0.0)
        )
    ]

    with pytest.raises(ValueError):

        detect_conflict(
            [],
            vehicle
        )


def test_empty_vehicle_trajectory():

    ego = [
        PredictedPosition(
            timestamp=1.0,
            position=(10.0, 0.0)
        )
    ]

    with pytest.raises(ValueError):

        detect_conflict(
            ego,
            []
        )

def test_assess_single_vehicle_threat():

    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        confidence=1.0
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        velocity=(-10.0, 0.0),
        confidence=0.9
    )

    threat = assess_vehicle_threat(
        ego,
        vehicle,
        time_horizon=3.0,
        interval=0.5
    )

    assert threat is not None

    assert threat.vehicle_id == "V001"

    assert threat.confidence == 0.9

    assert threat.minimum_distance == 0.0

    assert threat.time_to_closest_approach == 1.5

    assert threat.risk_level == RiskLevel.CRITICAL


def test_assess_multiple_threats():

    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0)
    )

    dangerous_vehicle = VehicleState(
        vehicle_id="V001",
        position=(30.0, 0.0),
        velocity=(-10.0, 0.0)
    )

    safe_vehicle = VehicleState(
        vehicle_id="V002",
        position=(0.0, 50.0),
        velocity=(0.0, 10.0)
    )

    threats = assess_all_threats(
        ego,
        [
            safe_vehicle,
            dangerous_vehicle
        ],
        time_horizon=3.0,
        interval=0.5
    )

    assert len(threats) == 2

    primary = get_primary_threat(
        threats
    )

    assert primary is not None

    assert primary.vehicle_id == "V001"

    assert primary.risk_level == RiskLevel.CRITICAL

def test_primary_threat_empty():

    primary = get_primary_threat([])

    assert primary is None

def test_relative_position_is_not_double_subtracted():

    ego = VehicleState(
        vehicle_id="EGO",
        position=(100.0, 100.0),
        velocity=(0.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(10.0, 0.0),
        velocity=(0.0, 0.0)
    )

    threat = assess_vehicle_threat(
        ego,
        vehicle,
        time_horizon=1.0,
        interval=0.5
    )

    assert threat is not None

    assert threat.minimum_distance == 10.0

def test_assess_vehicle_threat_uses_exact_closest_approach():

    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(0.0, 0.0)
    )

    vehicle = VehicleState(
        vehicle_id="V001",
        position=(10.0, 5.0),
        velocity=(-8.0, 0.0)
    )

    threat = assess_vehicle_threat(
        ego,
        vehicle,
        time_horizon=5.0,
        interval=0.5
    )

    assert threat is not None

    assert threat.time_to_closest_approach == 1.25

    assert threat.minimum_distance == 5.0

    assert threat.risk_level == RiskLevel.HIGH


def test_assess_vehicle_threat_accounts_for_braking():

    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(0.0, 0.0),
        acceleration=0.0
    )

    vehicle = VehicleState(
        vehicle_id="BRAKING_001",
        position=(30.0, 0.0),
        velocity=(-10.0, 0.0),
        acceleration=-5.0
    )

    threat = assess_vehicle_threat(
        ego,
        vehicle,
        time_horizon=5.0,
        interval=0.5
    )

    assert threat is not None

    assert threat.minimum_distance == 20.0

    assert threat.time_to_closest_approach == 2.0

def test_assess_vehicle_threat_uses_acceleration_vectors_for_different_headings():

    ego = VehicleState(
        vehicle_id="EGO",
        position=(0.0, 0.0),
        velocity=(10.0, 0.0),
        acceleration=-2.0
    )

    vehicle = VehicleState(
        vehicle_id="V_CROSS",
        position=(20.0, -10.0),
        velocity=(0.0, 10.0),
        acceleration=-4.0
    )

    threat = assess_vehicle_threat(
        ego,
        vehicle,
        time_horizon=5.0,
        interval=0.5
    )

    assert threat is not None

    assert threat.time_to_closest_approach == 5.0

    assert threat.minimum_distance == 11.18

def test_risk_boundary_at_3_meters_is_critical():

    result = evaluate_risk(
        minimum_distance=3.0,
        time_to_conflict=5.0
    )

    assert result == RiskLevel.CRITICAL


def test_risk_boundary_at_6_meters_and_3_seconds_is_high():

    result = evaluate_risk(
        minimum_distance=6.0,
        time_to_conflict=3.0
    )

    assert result == RiskLevel.HIGH


def test_risk_boundary_at_12_meters_and_5_seconds_is_medium():

    result = evaluate_risk(
        minimum_distance=12.0,
        time_to_conflict=5.0
    )

    assert result == RiskLevel.MEDIUM


def test_risk_just_outside_medium_boundary_is_low():

    result = evaluate_risk(
        minimum_distance=12.001,
        time_to_conflict=5.0
    )

    assert result == RiskLevel.LOW