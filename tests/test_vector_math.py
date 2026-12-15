import pytest

from app.retrieval.vector_math import Vector, cosine_similarity, dot_product, vector_norm


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ((1, 1, 1), (1, 1, 1), 1.0),
        ((1, 1), (1, -1), 0.0),
        ((1, 1, 1), (-1, -1, -1), -1.0),
        ((-1, 2), (-3, 6), 1.0),
        ((3, 4), (0, 5), 0.8),
        ((-1, 2, -2), (2, 0, 1), -4 / (3 * 5**0.5)),
    ],
    ids=["identical", "orthogonal", "opposite", "proportional", "positive", "mixed-signs"],
)
def test_cosine_similarity(left: Vector, right: Vector, expected: float) -> None:
    result = cosine_similarity(left, right)
    assert -1.0 <= result <= 1.0
    assert result == pytest.approx(expected, rel=1e-14, abs=1e-15)
    assert cosine_similarity(right, left) == pytest.approx(result, rel=1e-14, abs=1e-15)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([1, 3, -5], [4, -2, -1], 3.0),
        ([0, 0], [1, 2], 0.0),
        ([0.1, 0.2], [0.3, 0.4], 0.11),
        ([1e16, 1.0, -1e16], [1, 1, 1], 1.0),
    ],
)
def test_dot_product(left: Vector, right: Vector, expected: float) -> None:
    assert dot_product(left, right) == pytest.approx(expected, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        ([3, -4], 5.0),
        ((2, -3, 6), 7.0),
        ([0, 0], 0.0),
        ([3e200, 4e200], 5e200),
        ([3e-200, 4e-200], 5e-200),
    ],
)
def test_vector_norm(vector: Vector, expected: float) -> None:
    assert vector_norm(vector) == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_cosine_avoids_overflow_and_underflow_in_intermediate_products() -> None:
    tiny = 5e-324
    assert cosine_similarity([tiny, tiny], [1.7e308, 1.7e308]) == pytest.approx(1.0)


def test_empty_vectors_are_invalid() -> None:
    with pytest.raises(ValueError, match="empty"):
        vector_norm([])
    for operation in (dot_product, cosine_similarity):
        for left, right in (([], []), ([], [1]), ([1], [])):
            with pytest.raises(ValueError, match="empty"):
                operation(left, right)


def test_different_dimensions_are_invalid() -> None:
    for operation in (dot_product, cosine_similarity):
        with pytest.raises(ValueError, match="dimensionality"):
            operation([1], [1, 2])


@pytest.mark.parametrize(("left", "right"), [([0], [1]), ([1], [0]), ([0], [0])])
def test_cosine_similarity_is_undefined_for_zero_vectors(left: Vector, right: Vector) -> None:
    with pytest.raises(ValueError, match="nonzero"):
        cosine_similarity(left, right)


@pytest.mark.parametrize(
    ("component", "error", "message"),
    [
        ("2", TypeError, "int or float"),
        (None, TypeError, "int or float"),
        (1 + 2j, TypeError, "int or float"),
        (True, TypeError, "int or float"),
        (False, TypeError, "int or float"),
        (float("nan"), ValueError, "finite"),
        (float("inf"), ValueError, "finite"),
        (-float("inf"), ValueError, "finite"),
        (10**400, ValueError, "finite"),
    ],
)
def test_invalid_components(component: object, error: type[Exception], message: str) -> None:
    vector = [1, component]
    with pytest.raises(error, match=message):
        vector_norm(vector)
    for operation in (dot_product, cosine_similarity):
        with pytest.raises(error, match=message):
            operation(vector, [1, 2])
        with pytest.raises(error, match=message):
            operation([1, 2], vector)


def test_nonfinite_computation_raises_overflow_error() -> None:
    with pytest.raises(OverflowError, match="Dot product"):
        dot_product([1e308], [1e308])
    with pytest.raises(OverflowError, match="Vector norm"):
        vector_norm([1.7e308, 1.7e308])


def test_operations_leave_input_vectors_unchanged() -> None:
    left = [3, 4]
    right = [0, 5]
    dot_product(left, right)
    vector_norm(left)
    cosine_similarity(left, right)
    assert left == [3, 4]
    assert right == [0, 5]
