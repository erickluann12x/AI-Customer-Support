import pytest

from app.providers.embedding_provider import (
    EmbeddingInputError,
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingResponseError,
    validate_embedding_outputs,
)
from app.retrieval.vector_search import VectorEntry, search_top_k
from tests.fake_embedding_provider import FakeEmbeddingProvider


@pytest.mark.anyio
async def test_embeds_single_text_and_batch_in_input_order() -> None:
    provider: EmbeddingProvider = FakeEmbeddingProvider({"one": [3, 4], "two": [0, 1]})

    assert await provider.embed(("one",)) == ((3.0, 4.0),)
    texts = ["two", "one", "two"]
    embeddings = await provider.embed(texts)

    assert embeddings == ((0.0, 1.0), (3.0, 4.0), (0.0, 1.0))
    assert all(len(vector) == 2 for vector in embeddings)
    assert await provider.embed(texts) == embeddings
    assert texts == ["two", "one", "two"]


@pytest.mark.anyio
async def test_preserves_whitespace_case_and_unicode() -> None:
    provider = FakeEmbeddingProvider({"\t  Café  \n": [1, 0], "cafe\u0301": [0, 1]})

    assert await provider.embed(["\t  Café  \n", "cafe\u0301"]) == ((1.0, 0.0), (0.0, 1.0))


@pytest.mark.anyio
async def test_fake_isolated_from_mutations_to_fixtures() -> None:
    vector = [1, 2]
    fixtures = {"one": vector}
    provider = FakeEmbeddingProvider(fixtures)
    vector[0] = 99
    fixtures["one"] = [3, 4]

    assert await provider.embed(["one"]) == ((1.0, 2.0),)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("texts", "message"),
    [
        ([], "empty"),
        ([""], "blank"),
        (["valid", " \t\n\u00a0"], "blank"),
        ("valid", "sequence of strings"),
        (b"valid", "sequence of strings"),
        ({"valid"}, "sequence of strings"),
        (None, "sequence of strings"),
        (["valid", 7], "must be a string"),
    ],
)
async def test_rejects_invalid_inputs(texts: object, message: str) -> None:
    provider = FakeEmbeddingProvider({"valid": [1]})

    with pytest.raises(EmbeddingInputError, match=message):
        await provider.embed(texts)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("embeddings", "expected_count", "message"),
    [
        (None, 1, "sequence of embeddings"),
        ("vectors", 1, "sequence of embeddings"),
        ([], 1, "count"),
        ([[1]], 2, "count"),
        ([[1], [2]], 1, "count"),
        ([[1], None], 2, "sequence of components"),
        ([b"123"], 1, "sequence of components"),
        ([[]], 1, "empty"),
        ([[1, 0], [2]], 2, "dimensionality"),
        ([[1, True]], 1, "excluding bool"),
        ([["1"]], 1, "int or float"),
        ([[float("nan")]], 1, "finite"),
        ([[float("inf")]], 1, "finite"),
        ([[-float("inf")]], 1, "finite"),
        ([[10**400]], 1, "finite"),
        ([[0, -0.0]], 1, "nonzero"),
    ],
)
def test_rejects_invalid_embeddings(embeddings: object, expected_count: int, message: str) -> None:
    with pytest.raises(EmbeddingResponseError, match=message):
        validate_embedding_outputs(embeddings, expected_count=expected_count)


def test_output_validation_returns_immutable_float_vectors() -> None:
    raw = [[1, 2], [1.7e308, 1.7e308]]
    embeddings = validate_embedding_outputs(raw, expected_count=2)
    raw[0][0] = 99

    assert embeddings == ((1.0, 2.0), (1.7e308, 1.7e308))
    assert all(isinstance(component, float) for vector in embeddings for component in vector)


def test_fake_requires_consistent_dimensions_even_for_separate_calls() -> None:
    with pytest.raises(EmbeddingResponseError, match="dimensionality"):
        FakeEmbeddingProvider({"one": [1], "two": [1, 0]})


@pytest.mark.anyio
async def test_unknown_fixture_fails_the_entire_batch() -> None:
    provider = FakeEmbeddingProvider({"known": [1]})

    with pytest.raises(EmbeddingProviderError, match="No embedding fixture"):
        await provider.embed(["known", "unknown"])


@pytest.mark.anyio
async def test_provider_failure_propagates_to_caller() -> None:
    failure = EmbeddingProviderError("Simulated embedding failure.")
    provider: EmbeddingProvider = FakeEmbeddingProvider({"known": [1]}, failure=failure)

    with pytest.raises(EmbeddingProviderError) as raised:
        await provider.embed(["known"])

    assert raised.value is failure


@pytest.mark.anyio
async def test_retrieves_documents_by_ranking_synthetic_embeddings() -> None:
    documents = {
        "returns": "How returns work",
        "delivery": "Delivery estimates",
        "tracking": "How to track an order",
    }
    query = "Where is my order?"
    provider: EmbeddingProvider = FakeEmbeddingProvider({
        documents["returns"]: [0, 1],
        documents["delivery"]: [3, 4],
        documents["tracking"]: [2, 0],
        query: [1, 0],
    })

    document_vectors = await provider.embed(tuple(documents.values()))
    entries = [
        VectorEntry(entry_id, vector)
        for entry_id, vector in zip(documents, document_vectors, strict=True)
    ]
    (query_vector,) = await provider.embed([query])
    results = search_top_k(query_vector, entries, k=2)

    assert [result.entry_id for result in results] == ["tracking", "delivery"]
    assert [result.score for result in results] == pytest.approx([1.0, 0.6])
