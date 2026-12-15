"""Vector operations on nonempty sequences of finite int or float components.

Dimensionality is the number of components, d. Each operation takes O(d) time
and O(1) auxiliary space for ordinary sequences such as lists and tuples.
"""

from collections.abc import Sequence
from math import fsum, isfinite, sqrt, sumprod

type Vector = Sequence[int | float]


def _finite_float(component: int | float) -> float:
    if isinstance(component, bool) or not isinstance(component, (int, float)):
        raise TypeError("Vector components must be int or float, excluding bool.")
    try:
        value = float(component)
    except OverflowError as error:
        raise ValueError("Vector components must be finite floats.") from error
    if not isfinite(value):
        raise ValueError("Vector components must be finite floats.")
    return value


def _check_pair(left: Vector, right: Vector) -> None:
    if len(left) == 0 or len(right) == 0:
        raise ValueError("Vectors must not be empty.")
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimensionality.")


def _max_magnitude(vector: Vector) -> float:
    return max(abs(_finite_float(component)) for component in vector)


def _scaled_norm(vector: Vector, scale: float) -> float:
    return sqrt(fsum((component / scale) ** 2 for component in vector))


def dot_product(left: Vector, right: Vector) -> float:
    """Sum the products of corresponding components."""
    _check_pair(left, right)
    result = sumprod(map(_finite_float, left), map(_finite_float, right))
    if not isfinite(result):
        raise OverflowError("Dot product exceeded the finite float range.")
    return result


def vector_norm(vector: Vector) -> float:
    """Return the Euclidean length, the square root of the sum of squares."""
    if len(vector) == 0:
        raise ValueError("Vectors must not be empty.")
    scale = _max_magnitude(vector)
    if scale == 0.0:
        return 0.0
    result = scale * _scaled_norm(vector, scale)
    if not isfinite(result):
        raise OverflowError("Vector norm exceeded the finite float range.")
    return result


def cosine_similarity(left: Vector, right: Vector) -> float:
    """Return the cosine of the angle between nonzero vectors in [-1, 1]."""
    _check_pair(left, right)
    left_scale = _max_magnitude(left)
    right_scale = _max_magnitude(right)
    if left_scale == 0.0 or right_scale == 0.0:
        raise ValueError("Cosine similarity requires two nonzero vectors.")

    # Positive scaling preserves direction and keeps products in range.
    scaled_dot = sumprod(
        (component / left_scale for component in left),
        (component / right_scale for component in right),
    )
    scaled_norm_product = _scaled_norm(left, left_scale) * _scaled_norm(right, right_scale)
    similarity = scaled_dot / scaled_norm_product
    # Roundoff can push a result slightly beyond the mathematical range.
    return min(1.0, max(-1.0, similarity))
