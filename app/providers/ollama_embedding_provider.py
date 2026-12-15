"""Asynchronous batch embeddings through the local Ollama API."""

import asyncio
import logging
from collections.abc import Sequence
from json import JSONDecodeError
from time import perf_counter

import httpx

from app.config import Settings
from app.observability import log_event
from app.providers.embedding_provider import (
    EmbeddingBatch,
    EmbeddingProviderError,
    EmbeddingResponseError,
    validate_embedding_inputs,
    validate_embedding_outputs,
)
from app.providers.ollama_common import (
    model_for_log,
    ollama_client_context,
    optional_metric_integer,
    parse_integer_or_marker,
)

logger = logging.getLogger(__name__)


class OllamaEmbeddingConnectionError(EmbeddingProviderError):
    """The connection to Ollama failed."""


class OllamaEmbeddingTimeoutError(EmbeddingProviderError):
    """An HTTP operation timed out."""


class OllamaEmbeddingHTTPError(EmbeddingProviderError):
    """Ollama did not return a successful HTTP response."""


class OllamaEmbeddingProvider:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        """Use an injected client without taking ownership of it."""
        self._settings = settings
        self._client = client

    async def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        """Embed one batch verbatim, in order, without allowing truncation."""
        batch = validate_embedding_inputs(texts)
        settings = self._settings
        model = settings.ollama_embedding_model
        url = f"{str(settings.ollama_base_url).rstrip('/')}/api/embed"
        started = perf_counter()
        outcome = "unexpected_error"
        metrics: dict[str, int | float] = {}
        try:
            async with ollama_client_context(self._client) as client:
                response = await client.post(
                    url,
                    json={"model": model, "input": list(batch), "truncate": False},
                    timeout=settings.ollama_embedding_timeout_seconds,
                    follow_redirects=False,
                )
                response.raise_for_status()

            data = _decode_embedding_response(response)
            embeddings = validate_embedding_outputs(data.get("embeddings"), expected_count=len(batch))
            metrics["embedding_dimensions"] = len(embeddings[0])
            input_tokens = optional_metric_integer(data.get("prompt_eval_count"))
            if input_tokens is not None:
                metrics["input_tokens"] = input_tokens
            load_ns = optional_metric_integer(data.get("load_duration"))
            if load_ns is not None:
                metrics["model_load_ms"] = load_ns / 1_000_000
            outcome = "success"
            return embeddings
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except httpx.TimeoutException:
            outcome = "http_timeout"
            raise OllamaEmbeddingTimeoutError("An Ollama embedding HTTP operation timed out.") from None
        except (httpx.NetworkError, httpx.ProxyError):
            outcome = "connection_failure"
            raise OllamaEmbeddingConnectionError("Could not reach Ollama for embeddings.") from None
        except (httpx.DecodingError, EmbeddingResponseError):
            outcome = "invalid_response"
            raise EmbeddingResponseError("Ollama returned an invalid embedding response.") from None
        except (httpx.RequestError, httpx.HTTPStatusError):
            outcome = "http_failure"
            raise OllamaEmbeddingHTTPError("Ollama embedding HTTP request failed.") from None
        finally:
            log_event(
                logger,
                "embedding_attempt",
                provider="ollama",
                model=model_for_log(model),
                outcome=outcome,
                duration_ms=round((perf_counter() - started) * 1000, 3),
                batch_size=len(batch),
                **metrics,
            )


def _decode_embedding_response(response: httpx.Response) -> dict[str, object]:
    try:
        # Optional metadata can contain numbers outside the runtime's usable range.
        # The vector and metric validators decide which decoded values are usable.
        data = response.json(parse_int=parse_integer_or_marker)
    except (JSONDecodeError, UnicodeDecodeError, RecursionError):
        raise EmbeddingResponseError("Ollama returned invalid embedding JSON.") from None
    if not isinstance(data, dict):
        raise EmbeddingResponseError("Ollama embedding response must be an object.")
    return data
