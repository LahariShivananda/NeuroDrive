from backend.perception.heading import (
    HeadingRelation,
    normalize_heading,
    calculate_heading_difference,
    classify_heading_relation
)


def test_normalize_heading():

    assert normalize_heading(0) == 0
    assert normalize_heading(360) == 0
    assert normalize_heading(450) == 90
    assert normalize_heading(-90) == 270


def test_same_direction():

    result = classify_heading_relation(
        90,
        90
    )

    assert result == HeadingRelation.SAME_DIRECTION


def test_oncoming():

    result = classify_heading_relation(
        90,
        270
    )

    assert result == HeadingRelation.ONCOMING


def test_perpendicular():

    result = classify_heading_relation(
        0,
        90
    )

    assert result == HeadingRelation.PERPENDICULAR


def test_small_heading_difference():

    result = classify_heading_relation(
        10,
        40
    )

    assert result == HeadingRelation.SAME_DIRECTION


def test_heading_difference_wraparound():

    difference = calculate_heading_difference(
        350,
        10
    )

    assert difference == 20


def test_unknown_heading_difference():

    result = classify_heading_relation(
        0,
        50
    )

    assert result == HeadingRelation.UNKNOWN