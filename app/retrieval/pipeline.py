"""Build a reusable in-memory chunk index and query it with the same embedder."""

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType

from app.observability import log_event
from app.request_deadline import RequestDeadline, SupportDeadlineExceededError
from app.providers.embedding_provider import (
    EmbeddingProvider, EmbeddingProviderError, EmbeddingResponseError,
    validate_embedding_inputs, validate_embedding_outputs,
)
from app.retrieval.knowledge_base import DEFAULT_MAX_CHUNK_CHARS, Chunk, chunk_documents, load_documents
from app.retrieval.vector_search import VectorEntry, search_top_k

DEFAULT_EMBEDDING_BATCH_SIZE = 8
RETRIEVAL_INSTRUCTION = "Retrieve relevant customer support documents that answer the query."
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankedChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class RetrievalIndex:
    document_count: int
    embedding_dimensions: int
    _provider: EmbeddingProvider = field(repr=False)
    _entries: tuple[VectorEntry, ...] = field(repr=False)
    _chunks: Mapping[str, Chunk] = field(repr=False)

    @property
    def chunk_count(self) -> int:
        return len(self._entries)

    async def retrieve(
        self, query: str, *, top_k: int, instructed: bool = False, deadline: RequestDeadline | None = None,
    ) -> tuple[RankedChunk, ...]:
        """Rank chunks with the same provider configuration used for ingestion."""
        (query,) = validate_embedding_inputs((query,))
        _validate_positive_integer(top_k, "top_k")
        query_text = f"Instruct: {RETRIEVAL_INSTRUCTION}\nQuery: {query}" if instructed else query
        started = perf_counter()
        outcome = "unexpected_error"
        returned_count = 0
        try:
            if deadline is not None:
                deadline.check()
            response = await self._provider.embed((query_text,))
            (embedding,) = validate_embedding_outputs(response, expected_count=1)
            if len(embedding) != self.embedding_dimensions:
                raise EmbeddingResponseError("Query embedding dimension does not match the index.")
            if deadline is not None:
                deadline.check()
            hits = search_top_k(embedding, self._entries, top_k)
            ranked = tuple(RankedChunk(self._chunks[hit.entry_id], hit.score) for hit in hits)
            if deadline is not None:
                deadline.check()
            returned_count = len(ranked)
            outcome = "success"
            return ranked
        except SupportDeadlineExceededError:
            outcome = "deadline_exceeded"
            raise
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except EmbeddingProviderError:
            outcome = "embedding_error"
            raise
        finally:
            log_event(
                logger, "retrieval_search", requested_count=top_k, returned_count=returned_count,
                duration_ms=round((perf_counter() - started) * 1000, 3), outcome=outcome,
            )


async def ingest_knowledge_base(
    provider: EmbeddingProvider, *, batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS, deadline: RequestDeadline | None = None,
) -> RetrievalIndex:
    """Return a complete index. Keep the provider configuration fixed for its lifetime."""
    _validate_positive_integer(batch_size, "batch_size")
    started = perf_counter()
    outcome = "unexpected_error"
    document_count = chunk_count = batch_count = 0
    dimensions = 0
    try:
        if deadline is not None:
            deadline.check()
        documents = load_documents()
        document_count = len(documents)
        chunks = chunk_documents(documents, max_chunk_chars=max_chunk_chars)
        chunk_count = len(chunks)
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        if len(by_id) != chunk_count or not chunks:
            raise ValueError("The knowledge base must produce nonempty, uniquely identified chunks.")

        entries: list[VectorEntry] = []
        for start in range(0, chunk_count, batch_size):
            if deadline is not None:
                deadline.check()
            batch = chunks[start:start + batch_size]
            batch_count += 1
            response = await provider.embed(tuple(chunk.text for chunk in batch))
            embeddings = validate_embedding_outputs(response, expected_count=len(batch))
            batch_dimensions = len(embeddings[0])
            if dimensions and dimensions != batch_dimensions:
                raise EmbeddingResponseError("Embedding dimensions differ between document batches.")
            dimensions = batch_dimensions
            entries.extend(VectorEntry(chunk.chunk_id, vector) for chunk, vector in zip(batch, embeddings, strict=True))

        index = RetrievalIndex(document_count, dimensions, provider, tuple(entries), MappingProxyType(by_id))
        if deadline is not None:
            deadline.check()
        outcome = "success"
        return index
    except SupportDeadlineExceededError:
        outcome = "deadline_exceeded"
        raise
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    except EmbeddingProviderError:
        outcome = "embedding_error"
        raise
    except (OSError, ValueError, TypeError):
        outcome = "invalid_source_or_configuration"
        raise
    finally:
        log_event(
            logger, "retrieval_ingestion", document_count=document_count, chunk_count=chunk_count,
            embedding_batch_count=batch_count, embedding_dimensions=dimensions or None,
            duration_ms=round((perf_counter() - started) * 1000, 3), outcome=outcome,
        )


def _validate_positive_integer(value: int, name: str) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
