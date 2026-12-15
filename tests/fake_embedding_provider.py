"""Exact text lookup over synthetic vectors for deterministic tests."""

from collections.abc import Mapping, Sequence

from app.providers.embedding_provider import (
    EmbeddingBatch,
    EmbeddingProviderError,
    validate_embedding_inputs,
    validate_embedding_outputs,
)
from app.retrieval.vector_math import Vector


class FakeEmbeddingProvider:
    def __init__(
        self,
        fixtures: Mapping[str, Vector],
        *,
        failure: EmbeddingProviderError | None = None,
    ) -> None:
        texts = validate_embedding_inputs(tuple(fixtures))
        embeddings = validate_embedding_outputs(
            tuple(fixtures[text] for text in texts), expected_count=len(texts)
        )
        self._embeddings = dict(zip(texts, embeddings, strict=True))
        self._failure = failure

    async def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        batch = validate_embedding_inputs(texts)
        if self._failure is not None:
            raise self._failure
        try:
            return tuple(self._embeddings[text] for text in batch)
        except KeyError:
            raise EmbeddingProviderError("No embedding fixture for the requested text.") from None
