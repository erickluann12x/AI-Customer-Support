import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.observability import request_id_context
from app.providers.embedding_provider import (
    EmbeddingInputError,
    EmbeddingProvider,
    EmbeddingProviderError,
    EmbeddingResponseError,
)
from app.providers.ollama_embedding_provider import (
    OllamaEmbeddingConnectionError,
    OllamaEmbeddingHTTPError,
    OllamaEmbeddingProvider,
    OllamaEmbeddingTimeoutError,
)
from app.retrieval.vector_search import VectorEntry, search_top_k
from tests.conftest import ApplicationLogs

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize("texts", [("  Café\u0301\n",), ("  Café\u0301\n", "Entrega", "  Café\u0301\n")])
async def test_embed_posts_one_batch_verbatim(texts: tuple[str, ...]) -> None:
    vectors = tuple((index + 1.0, -0.5) for index in range(len(texts)))
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.method == "POST"
        assert request.url == "http://[::1]:12345/ollama/api/embed"
        assert json.loads(request.content) == {
            "model": "custom/embed:tag",
            "input": list(texts),
            "truncate": False,
        }
        assert request.extensions["timeout"] == dict.fromkeys(("connect", "read", "write", "pool"), 2.5)
        return httpx.Response(200, json={"embeddings": vectors})

    settings = Settings(
        ollama_base_url="http://[::1]:12345/ollama/",
        ollama_embedding_model="custom/embed:tag",
        ollama_embedding_timeout_seconds=2.5,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider: EmbeddingProvider = OllamaEmbeddingProvider(settings, client)
        result = await provider.embed(texts)
        assert not client.is_closed

    assert len(requests) == 1
    assert result == vectors
    assert isinstance(result, tuple)
    assert all(isinstance(vector, tuple) for vector in result)
    assert all(type(component) is float for vector in result for component in vector)


@pytest.mark.parametrize("texts", [[], "text", b"text", [""], [" \t\n"], ["valid", 7]])
async def test_invalid_inputs_never_reach_transport(texts: object, app_logs: ApplicationLogs) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        pytest.fail("Invalid input reached transport")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(EmbeddingInputError):
            await OllamaEmbeddingProvider(Settings(), client).embed(texts)

    assert app_logs.events("embedding_attempt") == []


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"{private-response", id="malformed-json"),
        pytest.param(b"\xff", id="invalid-encoding"),
        pytest.param(b"[]", id="non-object"),
        pytest.param(b"{}", id="missing-embeddings"),
        pytest.param(b'{"embeddings":null}', id="null-embeddings"),
        pytest.param(b'{"embeddings":[1,2]}', id="non-vector"),
        pytest.param(b'{"embeddings":[[1]]}', id="wrong-count"),
        pytest.param(b'{"embeddings":[[],[1]]}', id="empty-vector"),
        pytest.param(b'{"embeddings":[[1],[1,2]]}', id="unequal-dimensions"),
        pytest.param(b'{"embeddings":[["private-response"],[1]]}', id="string-component"),
        pytest.param(b'{"embeddings":[[null],[1]]}', id="null-component"),
        pytest.param(b'{"embeddings":[[true],[1]]}', id="boolean-component"),
        pytest.param(b'{"embeddings":[[NaN],[1]]}', id="nan-component"),
        pytest.param(b'{"embeddings":[[1e999],[1]]}', id="infinite-component"),
        pytest.param(b'{"embeddings":[[' + b"9" * 5000 + b'],[1]]}', id="huge-integer-component"),
        pytest.param(b'{"embeddings":[[0,-0.0],[1,2]]}', id="zero-vector"),
    ],
)
async def test_rejects_invalid_responses(body: bytes, app_logs: ApplicationLogs) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(EmbeddingResponseError) as error:
            await OllamaEmbeddingProvider(Settings(), client).embed(["private-input", "test"])
        assert not client.is_closed

    assert str(error.value) == "Ollama returned an invalid embedding response."
    [event] = app_logs.events("embedding_attempt")
    assert event["outcome"] == "invalid_response"
    assert "embedding_dimensions" not in event
    assert "private" not in app_logs.getvalue()


@pytest.mark.parametrize("status_code", [307, 404, 500])
async def test_http_failures_do_not_redirect_or_retry(status_code: int, app_logs: ApplicationLogs) -> None:
    urls: list[httpx.URL] = []

    def handle(request: httpx.Request) -> httpx.Response:
        urls.append(request.url)
        return httpx.Response(
            status_code,
            headers={"Location": "https://external.invalid/redirect"},
            text="private-response",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
        with pytest.raises(OllamaEmbeddingHTTPError) as error:
            await OllamaEmbeddingProvider(Settings(), client).embed(["private-input"])

    assert urls == [httpx.URL("http://127.0.0.1:11434/api/embed")]
    assert "private" not in str(error.value)
    [event] = app_logs.events("embedding_attempt")
    assert event["outcome"] == "http_failure"
    assert "private" not in app_logs.getvalue()


@pytest.mark.parametrize(
    ("failure", "error_type", "outcome"),
    [
        (httpx.ConnectError, OllamaEmbeddingConnectionError, "connection_failure"),
        (httpx.ConnectTimeout, OllamaEmbeddingTimeoutError, "http_timeout"),
        (httpx.ReadTimeout, OllamaEmbeddingTimeoutError, "http_timeout"),
        (httpx.RemoteProtocolError, OllamaEmbeddingHTTPError, "http_failure"),
        (httpx.DecodingError, EmbeddingResponseError, "invalid_response"),
    ],
)
async def test_maps_transport_failures_and_closes_owned_client(
    failure: type[httpx.RequestError],
    error_type: type[EmbeddingProviderError],
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
    app_logs: ApplicationLogs,
) -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise failure("private-transport-detail", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    def create_client(*, trust_env: bool) -> httpx.AsyncClient:
        assert trust_env is False
        return client

    monkeypatch.setattr(httpx, "AsyncClient", create_client)
    with pytest.raises(error_type) as error:
        await OllamaEmbeddingProvider(Settings()).embed(["private-input"])

    assert client.is_closed
    assert calls == 1
    assert "private" not in str(error.value)
    assert error.value.__suppress_context__
    [event] = app_logs.events("embedding_attempt")
    assert event["outcome"] == outcome
    assert "private" not in app_logs.getvalue()


async def test_closes_owned_client_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1]]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    def create_client(*, trust_env: bool) -> httpx.AsyncClient:
        assert trust_env is False
        return client

    monkeypatch.setattr(httpx, "AsyncClient", create_client)
    assert await OllamaEmbeddingProvider(Settings()).embed(["test"]) == ((1.0,),)
    assert client.is_closed


@pytest.mark.parametrize("owned", [True, False])
async def test_propagates_cancellation_and_preserves_client_ownership(
    owned: bool, monkeypatch: pytest.MonkeyPatch, app_logs: ApplicationLogs,
) -> None:
    started = asyncio.Event()
    blocked = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        started.set()
        await blocked.wait()
        pytest.fail("Cancelled HTTP request resumed")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    def create_client(*, trust_env: bool) -> httpx.AsyncClient:
        assert trust_env is False
        return client

    monkeypatch.setattr(httpx, "AsyncClient", create_client)
    provider = OllamaEmbeddingProvider(Settings(), None if owned else client)
    try:
        task = asyncio.create_task(provider.embed(["test"]))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert client.is_closed is owned
    finally:
        await client.aclose()

    [event] = app_logs.events("embedding_attempt")
    assert event["outcome"] == "cancelled"


async def test_programming_errors_propagate(app_logs: ApplicationLogs) -> None:
    defect = RuntimeError("private-programming-detail")

    def handle(request: httpx.Request) -> httpx.Response:
        raise defect

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(RuntimeError) as error:
            await OllamaEmbeddingProvider(Settings(), client).embed(["test"])

    assert error.value is defect
    [event] = app_logs.events("embedding_attempt")
    assert event["outcome"] == "unexpected_error"
    assert "private" not in app_logs.getvalue()


async def test_logs_only_safe_fields_and_uses_request_context(app_logs: ApplicationLogs) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "model": "private-server-model",
            "embeddings": [[0.712345, -0.812345]],
            "prompt_eval_count": 23,
            "load_duration": 2_500_000,
            "eval_count": 111,
            "eval_duration": 10_000_000,
            "body": "private-response",
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = OllamaEmbeddingProvider(Settings(), client)
        token = request_id_context.set("a" * 32)
        try:
            await provider.embed(["private-customer-input"])
        finally:
            request_id_context.reset(token)

    [event] = app_logs.events("embedding_attempt")
    assert event.pop("timestamp").endswith("Z")
    assert event.pop("duration_ms") >= 0
    assert event == {
        "level": "INFO",
        "logger": "app.providers.ollama_embedding_provider",
        "event": "embedding_attempt",
        "request_id": "a" * 32,
        "provider": "ollama",
        "model": "qwen3-embedding:0.6b",
        "outcome": "success",
        "batch_size": 1,
        "embedding_dimensions": 2,
        "input_tokens": 23,
        "model_load_ms": 2.5,
    }
    assert "private" not in app_logs.getvalue()
    assert "0.712345" not in app_logs.getvalue()


@pytest.mark.parametrize("value", [b"true", b"-1", b"1.5", b'"42"', b"NaN", b"1e999", b"9" * 5000])
async def test_ignores_invalid_optional_metrics(value: bytes, app_logs: ApplicationLogs) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        body = b'{"embeddings":[[1]],"prompt_eval_count":' + value + b',"load_duration":' + value + b"}"
        return httpx.Response(200, content=body)

    settings = Settings(ollama_embedding_model="private-user:private-key@host/model")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        assert await OllamaEmbeddingProvider(settings, client).embed(["test"]) == ((1.0,),)

    [event] = app_logs.events("embedding_attempt")
    assert event["outcome"] == "success"
    assert event["request_id"] is None
    assert event["model"] is None
    assert "input_tokens" not in event
    assert "model_load_ms" not in event
    assert "private" not in app_logs.getvalue()


async def test_each_metric_is_independent_and_zero_is_valid(app_logs: ApplicationLogs) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1]], "load_duration": 0})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        assert await OllamaEmbeddingProvider(Settings(), client).embed(["test"]) == ((1.0,),)

    [event] = app_logs.events("embedding_attempt")
    assert event["model_load_ms"] == 0.0
    assert "input_tokens" not in event


async def test_simulated_embeddings_feed_exact_vector_search() -> None:
    fixtures = {"returns": [0, 1], "shipping": [3, 4], "tracking": [2, 0], "where is my order?": [1, 0]}

    def handle(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json={"embeddings": [fixtures[text] for text in texts]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = OllamaEmbeddingProvider(Settings(), client)
        document_ids = ("returns", "shipping", "tracking")
        vectors = await provider.embed(document_ids)
        (query,) = await provider.embed(["where is my order?"])

    entries = [VectorEntry(entry_id, vector) for entry_id, vector in zip(document_ids, vectors, strict=True)]
    results = search_top_k(query, entries, k=2)
    assert [result.entry_id for result in results] == ["tracking", "shipping"]
    assert [result.score for result in results] == pytest.approx([1.0, 0.6])
