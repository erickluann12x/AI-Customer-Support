import asyncio
from collections.abc import Sequence

import pytest

from app.providers.embedding_provider import EmbeddingInputError, EmbeddingProviderError, EmbeddingResponseError
from app.retrieval import pipeline
from app.retrieval.knowledge_base import chunk_documents, load_documents
from app.retrieval.pipeline import ingest_knowledge_base
from tests.conftest import ApplicationLogs

pytestmark = pytest.mark.anyio


class RecordingProvider:
    def __init__(self, *responses: object) -> None:
        self.responses = iter(responses)
        self.calls: list[tuple[str, ...]] = []

    async def embed(self, texts: Sequence[str]) -> object:
        self.calls.append(tuple(texts))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


async def test_ingests_bounded_batches_and_reuses_vectors_with_source_order(app_logs: ApplicationLogs) -> None:
    chunks = chunk_documents(load_documents())
    vectors = [[1, 0] if chunk.document_id == "returns" else [0, 1] for chunk in chunks]
    provider = RecordingProvider(*(vectors[i:i + 7] for i in range(0, len(chunks), 7)), [[1, 0]], [[1, 0]])
    index = await ingest_knowledge_base(provider, batch_size=7)
    assert index.document_count == 8
    assert index.chunk_count == 33
    assert index.embedding_dimensions == 2
    assert [len(batch) for batch in provider.calls] == [7, 7, 7, 7, 5]
    assert tuple(text for batch in provider.calls for text in batch) == tuple(chunk.text for chunk in chunks)

    for vector in vectors:
        vector[:] = [0, 1]
    query = "  consulta privada  "
    plain = await index.retrieve(query, top_k=3)
    instructed = await index.retrieve(query, top_k=3, instructed=True)
    assert plain == instructed
    assert tuple(hit.chunk for hit in plain) == tuple(chunk for chunk in chunks if chunk.document_id == "returns")[:3]
    assert [hit.score for hit in plain] == [1.0, 1.0, 1.0]
    assert plain[1].chunk.source_filename == "returns.md"
    assert plain[1].chunk.section == ("Devoluções por desistência", "Prazo e condições")
    assert provider.calls[-2:] == [
        (query,), ("Instruct: Retrieve relevant customer support documents that answer the query.\nQuery: " + query,),
    ]
    [event] = app_logs.events("retrieval_ingestion")
    assert event["outcome"] == "success"
    assert event["embedding_batch_count"] == 5
    assert event["chunk_count"] == 33
    assert [event["returned_count"] for event in app_logs.events("retrieval_search")] == [3, 3]
    assert query not in app_logs.getvalue()
    assert chunks[0].text not in app_logs.getvalue()


@pytest.mark.parametrize("batch_size,error", [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)])
async def test_invalid_batch_size_never_calls_provider(batch_size: int, error: type[Exception]) -> None:
    provider = RecordingProvider()
    with pytest.raises(error, match="batch_size"):
        await ingest_knowledge_base(provider, batch_size=batch_size)
    assert not provider.calls


async def test_duplicate_chunk_identifiers_fail_before_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = chunk_documents(load_documents())[0]
    monkeypatch.setattr(pipeline, "chunk_documents", lambda *args, **kwargs: (chunk, chunk))
    provider = RecordingProvider()
    with pytest.raises(ValueError, match="uniquely identified chunks"):
        await ingest_knowledge_base(provider)
    assert not provider.calls


@pytest.mark.parametrize("invalid", [[], [[0, 0]], [[True, 1]], [[1, 1, 1]]])
async def test_later_invalid_batch_has_no_published_index(invalid: object, app_logs: ApplicationLogs) -> None:
    provider = RecordingProvider([[1, 2]], invalid)
    with pytest.raises(EmbeddingResponseError):
        await ingest_knowledge_base(provider, batch_size=1)
    assert len(provider.calls) == 2
    [event] = app_logs.events("retrieval_ingestion")
    assert event["outcome"] == "embedding_error"


async def test_provider_exception_propagates_after_successful_batch(app_logs: ApplicationLogs) -> None:
    failure = EmbeddingProviderError("private error detail")
    provider = RecordingProvider([[1, 2]], failure)
    with pytest.raises(EmbeddingProviderError) as raised:
        await ingest_knowledge_base(provider, batch_size=1)
    assert raised.value is failure
    assert len(provider.calls) == 2
    assert "private error detail" not in app_logs.getvalue()


@pytest.mark.parametrize("stage", ["ingestion", "query"])
async def test_cancellation_propagates(stage: str, app_logs: ApplicationLogs) -> None:
    started = asyncio.Event()

    class BlockingProvider:
        async def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
            if (stage == "ingestion" and texts[0].startswith("##")) or texts == ("query",):
                started.set()
                await asyncio.Future()
            return ((1.0,),) * len(texts)

    provider = BlockingProvider()
    if stage == "ingestion":
        operation = ingest_knowledge_base(provider, batch_size=1)
        event_name = "retrieval_ingestion"
    else:
        index = await ingest_knowledge_base(provider)
        operation = index.retrieve("query", top_k=1)
        event_name = "retrieval_search"
    task = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    [event] = app_logs.events(event_name)
    assert event["outcome"] == "cancelled"


async def test_query_validation_and_wrong_dimension(app_logs: ApplicationLogs) -> None:
    provider = RecordingProvider([[1]] * 33, [[1, 1]])
    index = await ingest_knowledge_base(provider, batch_size=33)
    with pytest.raises(EmbeddingInputError):
        await index.retrieve(" \t", top_k=3, instructed=True)
    with pytest.raises(ValueError, match="top_k"):
        await index.retrieve("query", top_k=0)
    with pytest.raises(TypeError, match="top_k"):
        await index.retrieve("query", top_k=True)
    assert len(provider.calls) == 1
    with pytest.raises(EmbeddingResponseError, match="dimension"):
        await index.retrieve("query", top_k=3)
    [event] = app_logs.events("retrieval_search")
    assert event["requested_count"] == 3
    assert event["returned_count"] == 0
    assert event["outcome"] == "embedding_error"
