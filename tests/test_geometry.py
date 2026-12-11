import math

import pytest

from spotter_ml.core.geometry import (
    angle_at_point, angle_between_vectors, angular_velocity, euclidean_distance,
    normalize_vector, normalized_displacement,
)


@pytest.mark.parametrize("third, expected", [((1, 0), 0), ((0, 1), 90), ((-1, 0), 180)])
def test_known_angles(third, expected):
    assert angle_at_point((1, 0), (0, 0), third) == pytest.approx(expected)


def test_vector_angle_and_zero_length():
    assert angle_between_vectors((1, 0), (0, -1)) == pytest.approx(90)
    assert angle_between_vectors((0, 0), (1, 0)) is None
    assert angle_at_point((0, 0), (0, 0), (1, 0)) is None
    assert normalize_vector((0, 0)) is None
    assert normalize_vector((3, 4)) == pytest.approx((0.6, 0.8))


def test_distances_and_displacement():
    assert euclidean_distance((0, 0), (3, 4)) == 5
    assert normalized_displacement((1, 2), (4, 6), 5) == pytest.approx((0.6, 0.8))
    assert normalized_displacement((0, 0), (1, 1), 0) is None


def test_missing_and_invalid_points():
    assert euclidean_distance(None, (1, 1)) is None
    assert angle_at_point((1, 0), None, (0, 1)) is None
    assert normalize_vector((math.nan, 1)) is None
    assert angle_between_vectors((math.inf, 1), (0, 1)) is None
    assert normalized_displacement((0, 0), (1, 1), math.nan) is None


def test_velocity_uses_actual_elapsed_time_and_rejects_gaps():
    assert angular_velocity(60, 90, 1250, 1000) == pytest.approx(-120)
    assert angular_velocity(90, 60, 1100, 1000) == pytest.approx(300)
    assert angular_velocity(60, 90, 1000, 1000) is None
    assert angular_velocity(60, 90, 1700, 1000) is None
    assert angular_velocity(None, 90, 1250, 1000) is None

