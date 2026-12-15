"""Provider-independent contract and validation for batch text embeddings."""

from collections.abc import Sequence
from typing import Protocol

from app.retrieval.vector_math import cosine_similarity

type Embedding = tuple[float, ...]
type EmbeddingBatch = tuple[Embedding, ...]


class EmbeddingProviderError(RuntimeError):
    """An expected failure while generating embeddings."""


class EmbeddingInputError(EmbeddingProviderError):
    """The caller supplied an invalid batch of texts."""


class EmbeddingResponseError(EmbeddingProviderError):
    """The provider returned missing or invalid embeddings."""


class EmbeddingProvider(Protocol):
    async def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        """Embed a nonempty batch of nonblank strings, preserving text verbatim.

        Return one immutable, nonempty vector of finite floats per input, in
        input order. Each vector has nonzero magnitude and all vectors from
        the same embedding configuration have the same dimensionality.
        Raise EmbeddingProviderError or a subclass for expected failures.
        """
        ...


def validate_embedding_inputs(texts: object) -> tuple[str, ...]:
    """Snapshot a batch as a tuple without changing its text or order."""
    if not isinstance(texts, Sequence) or isinstance(texts, (str, bytes, bytearray)):
        raise EmbeddingInputError("Embedding inputs must be a sequence of strings.")
    if not texts:
        raise EmbeddingInputError("The embedding input batch must not be empty.")

    batch: list[str] = []
    for text in texts:
        if not isinstance(text, str):
            raise EmbeddingInputError("Each embedding input must be a string.")
        if not text or text.isspace():
            raise EmbeddingInputError("Embedding inputs must not be blank.")
        batch.append(text)
    return tuple(batch)


def validate_embedding_outputs(embeddings: object, *, expected_count: int) -> EmbeddingBatch:
    """Check a raw, ordered response and freeze it as tuples of floats."""
    if not isinstance(embeddings, Sequence) or isinstance(embeddings, (str, bytes, bytearray)):
        raise EmbeddingResponseError("The provider must return a sequence of embeddings.")
    if not embeddings or len(embeddings) != expected_count:
        raise EmbeddingResponseError("The embedding count must match the nonempty input batch.")

    batch: list[Embedding] = []
    for vector in embeddings:
        if not isinstance(vector, Sequence) or isinstance(vector, (str, bytes, bytearray)):
            raise EmbeddingResponseError("Each embedding must be a sequence of components.")
        components = tuple(vector)
        try:
            # Cosine applies the same finite and nonzero checks as retrieval, even
            # when the unscaled norm would overflow.
            cosine_similarity(components, components)
        except (TypeError, ValueError) as error:
            raise EmbeddingResponseError(str(error)) from error
        if batch and len(components) != len(batch[0]):
            raise EmbeddingResponseError("Embeddings must have the same dimensionality.")
        batch.append(tuple(float(component) for component in components))
    return tuple(batch)
