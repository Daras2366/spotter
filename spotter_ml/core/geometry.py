"""Small 2D geometry helpers. Invalid or degenerate inputs return None."""

import math


Point = tuple[float, float]


def _valid(point: Point | None) -> bool:
    try:
        return point is not None and len(point) == 2 and all(math.isfinite(v) for v in point)
    except (TypeError, ValueError):
        return False


def euclidean_distance(a: Point | None, b: Point | None) -> float | None:
    if not _valid(a) or not _valid(b):
        return None
    return math.hypot(b[0] - a[0], b[1] - a[1])


def normalize_vector(vector: Point | None) -> Point | None:
    if not _valid(vector):
        return None
    length = math.hypot(*vector)
    if length == 0 or not math.isfinite(length):
        return None
    return vector[0] / length, vector[1] / length


def angle_between_vectors(a: Point | None, b: Point | None) -> float | None:
    unit_a = normalize_vector(a)
    unit_b = normalize_vector(b)
    if unit_a is None or unit_b is None:
        return None
    dot = unit_a[0] * unit_b[0] + unit_a[1] * unit_b[1]
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def angle_at_point(a: Point | None, vertex: Point | None, c: Point | None) -> float | None:
    if not _valid(a) or not _valid(vertex) or not _valid(c):
        return None
    return angle_between_vectors(
        (a[0] - vertex[0], a[1] - vertex[1]),
        (c[0] - vertex[0], c[1] - vertex[1]),
    )


def normalized_displacement(origin: Point | None, target: Point | None, scale: float | None) -> Point | None:
    if not _valid(origin) or not _valid(target) or scale is None or not math.isfinite(scale) or scale <= 0:
        return None
    return (target[0] - origin[0]) / scale, (target[1] - origin[1]) / scale


def angular_velocity(
    current_angle: float | None,
    previous_angle: float | None,
    current_ms: int,
    previous_ms: int | None,
    max_gap_ms: int = 500,
) -> float | None:
    """Signed degrees/second; positive means the angle is opening."""
    if (
        current_angle is None or previous_angle is None or previous_ms is None
        or not math.isfinite(current_angle) or not math.isfinite(previous_angle)
        or current_ms <= previous_ms or current_ms - previous_ms > max_gap_ms
    ):
        return None
    return (current_angle - previous_angle) * 1000 / (current_ms - previous_ms)

