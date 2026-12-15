import pytest

from app.retrieval.vector_math import Vector
from app.retrieval.vector_search import SearchResult, VectorEntry, search_top_k


def test_search_ranks_by_descending_cosine_similarity() -> None:
    entries = [
        VectorEntry("opposite", [-1, 0]),
        VectorEntry("orthogonal", [0, 1]),
        VectorEntry("partial", [3, 4]),
        VectorEntry("identical", [1, 0]),
    ]

    results = search_top_k([1, 0], entries, k=10)

    assert [result.entry_id for result in results] == [
        "identical", "partial", "orthogonal", "opposite",
    ]
    assert [result.score for result in results] == pytest.approx([1.0, 0.6, 0.0, -1.0])


def test_search_preserves_input_order_for_ties_at_cutoff() -> None:
    entries = (
        VectorEntry("z", [3, 4]),
        VectorEntry("best", [1, 0]),
        VectorEntry("a", [3, -4]),
    )

    assert search_top_k([1, 0], entries, k=1) == [SearchResult("best", 1.0)]
    top_two = search_top_k([1, 0], iter(entries), k=2)
    all_results = search_top_k([1, 0], entries, k=3)
    assert [result.entry_id for result in top_two] == ["best", "z"]
    assert [result.entry_id for result in all_results] == ["best", "z", "a"]


def test_search_returns_empty_list_for_empty_collection() -> None:
    assert search_top_k([1], [], k=3) == []
    # Cosine remains defined even if the unscaled Euclidean norm would overflow.
    assert search_top_k([1.7e308, 1.7e308], iter(()), k=1) == []


@pytest.mark.parametrize("k", [True, False, 1.0, "1", None])
def test_search_rejects_invalid_k_types(k: object) -> None:
    with pytest.raises(TypeError, match="integer"):
        search_top_k([1], [], k=k)


@pytest.mark.parametrize("k", [0, -1])
def test_search_rejects_nonpositive_k(k: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        search_top_k([1], [], k=k)


@pytest.mark.parametrize("entries", [(), (VectorEntry("valid", [1, 0]),)])
@pytest.mark.parametrize(
    ("query", "error", "message"),
    [
        ([], ValueError, "empty"),
        ([0, 0], ValueError, "nonzero"),
        ([True, 0], TypeError, "int or float"),
        (["1", 0], TypeError, "int or float"),
        ([float("nan"), 0], ValueError, "finite"),
        ([float("inf"), 0], ValueError, "finite"),
    ],
)
def test_search_validates_query_even_without_entries(
    query: Vector, error: type[Exception], message: str, entries: tuple[VectorEntry, ...]
) -> None:
    with pytest.raises(error, match=message):
        search_top_k(query, entries, k=1)


@pytest.mark.parametrize(
    ("embedding", "error", "message"),
    [
        ([1], ValueError, "dimensionality"),
        ([], ValueError, "empty"),
        ([0, 0], ValueError, "nonzero"),
        ([0, False], TypeError, "int or float"),
        ([0, None], TypeError, "int or float"),
        ([0, float("nan")], ValueError, "finite"),
        ([0, -float("inf")], ValueError, "finite"),
    ],
)
def test_search_validates_all_stored_vectors(
    embedding: Vector, error: type[Exception], message: str
) -> None:
    entries = [VectorEntry("valid", [1, 0]), VectorEntry("invalid", embedding)]
    with pytest.raises(error, match=message):
        search_top_k([1, 0], entries, k=1)


@pytest.mark.parametrize(
    ("entry_id", "error", "message"),
    [
        (1, TypeError, "strings"),
        (None, TypeError, "strings"),
        ("", ValueError, "blank"),
        (" \t", ValueError, "blank"),
    ],
)
def test_search_rejects_invalid_entry_ids(
    entry_id: str, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        search_top_k([1], [VectorEntry(entry_id, [1])], k=1)


def test_search_rejects_duplicate_entry_ids_even_beyond_k() -> None:
    entries = [VectorEntry("same", [1]), VectorEntry("same", [-1])]
    with pytest.raises(ValueError, match="Duplicate entry ID"):
        search_top_k([1], entries, k=1)


def test_search_rejects_malformed_entries() -> None:
    with pytest.raises(TypeError, match="VectorEntry"):
        search_top_k([1], [None], k=1)


def test_repeated_search_is_consistent_and_preserves_inputs() -> None:
    query = [1, 0]
    first_embedding = [0, 1]
    second_embedding = [1, 0]
    first = VectorEntry("A", first_embedding)
    second = VectorEntry("a", second_embedding)
    entries = [first, second]

    expected = [SearchResult("a", 1.0), SearchResult("A", 0.0)]
    assert search_top_k(query, entries, k=2) == expected
    assert search_top_k(query, entries, k=2) == expected
    assert entries == [first, second]
    assert query == [1, 0]
    assert first_embedding == [0, 1]
    assert second_embedding == [1, 0]
