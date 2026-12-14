import json

import httpx
import pytest

from app.config import Settings
from app.providers import ollama_provider
from app.providers.llm_provider import LLMProvider
from app.providers.ollama_provider import (
    SYSTEM_PROMPT,
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaProvider,
    OllamaResponseError,
    OllamaTimeoutError,
)
from tests.conftest import ApplicationLogs

pytestmark = pytest.mark.anyio

_PROVIDER_MEASUREMENTS = {
    "input_tokens", "output_tokens", "model_load_ms", "prompt_eval_ms",
    "generation_ms", "ollama_total_ms", "output_tokens_per_second", "done_reason",
}


async def test_inference_logs_ollama_measurements_and_separate_http_latency(
    app_logs: ApplicationLogs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = iter((10.0, 10.002, 10.122, 10.125))
    monkeypatch.setattr(ollama_provider, "perf_counter", lambda: next(readings))

    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "private-provider-model",
                "message": {"content": "private-assistant-text", "thinking": "private-thinking"},
                "done": True,
                "done_reason": "stop",
                "total_duration": 875_125_000,
                "load_duration": 100_250_000,
                "prompt_eval_count": 50,
                "prompt_eval_duration": 250_000_000,
                "eval_count": 20,
                "eval_duration": 500_000_000,
            },
        )

    settings = Settings(ollama_model="team/model:fixture")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        provider = OllamaProvider(settings, client)
        assert await provider.generate_response("private-customer-text") == "private-assistant-text"

    [event] = app_logs.events()
    assert event["event"] == "inference_attempt" and event["outcome"] == "success"
    assert event["model"] == "team/model:fixture"
    assert event["duration_ms"] == 125 and event["http_duration_ms"] == 120
    assert {key: event[key] for key in _PROVIDER_MEASUREMENTS} == {
        "input_tokens": 50,
        "output_tokens": 20,
        "model_load_ms": 100.25,
        "prompt_eval_ms": 250,
        "generation_ms": 500,
        "ollama_total_ms": 875.125,
        "output_tokens_per_second": 40,
        "done_reason": "stop",
    }
    assert "private-" not in app_logs.getvalue()


@pytest.mark.parametrize(
    "optional_value", [True, False, -1, 1.5, "40", None, [], {}, 1 << 63],
)
async def test_invalid_optional_measures_preserve_valid_inference(
    optional_value: object, app_logs: ApplicationLogs,
) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        metadata = dict.fromkeys(
            (
                "total_duration", "load_duration", "prompt_eval_count",
                "prompt_eval_duration", "eval_count", "eval_duration",
            ),
            optional_value,
        )
        return httpx.Response(
            200,
            json={
                **metadata,
                "message": {"content": "Resposta válida."},
                "done_reason": "private-provider-reason",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        assert await OllamaProvider(Settings(), client).generate_response("Olá") == "Resposta válida."

    [event] = app_logs.events()
    assert event["outcome"] == "success"
    assert _PROVIDER_MEASUREMENTS.isdisjoint(event)
    assert "private-provider-reason" not in app_logs.getvalue()


@pytest.mark.parametrize(("duration", "rate"), [(0, None), (1, 0)])
async def test_throughput_requires_positive_duration_and_preserves_reported_zero(
    duration: int, rate: int | None, app_logs: ApplicationLogs,
) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"message": {"content": "Olá"}, "eval_count": 0, "eval_duration": duration}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        assert await OllamaProvider(Settings(), client).generate_response("Olá") == "Olá"

    [event] = app_logs.events("inference_attempt")
    assert event["output_tokens"] == 0
    assert event["generation_ms"] == duration / 1_000_000
    assert event.get("output_tokens_per_second") == rate
    assert "input_tokens" not in event and "done_reason" not in event
    assert ("output_tokens_per_second" in event) == (rate is not None)


async def test_unconvertible_numbers_are_tolerated_only_in_optional_metrics(
    app_logs: ApplicationLogs,
) -> None:
    huge_number = b"9" * 5000
    valid_reply = (
        b'{"message":{"content":"hello"},"eval_duration":1e309,"eval_count":'
        + huge_number
        + b',"total_duration":{"nested":NaN},"load_duration":-Infinity,"prompt_eval_count":4}'
    )
    invalid_reply = (
        b'{"eval_duration":1e309,"message":{"content":"hello","nested":'
        b'{"eval_count":NaN,"eval_count":3}}}'
    )
    replies = iter((valid_reply, invalid_reply))

    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=next(replies))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        provider = OllamaProvider(Settings(), client)
        assert await provider.generate_response("hello") == "hello"
        with pytest.raises(OllamaResponseError, match="invalid JSON"):
            await provider.generate_response("hello")

    succeeded, failed = app_logs.events("inference_attempt")
    assert _PROVIDER_MEASUREMENTS.intersection(succeeded) == {"input_tokens"}
    assert succeeded["input_tokens"] == 4
    assert failed["outcome"] == "invalid_response"
    assert _PROVIDER_MEASUREMENTS.isdisjoint(failed)


@pytest.mark.parametrize("model", ["private-user:private-key@host/model", "x" * 129])
async def test_unapproved_model_format_is_omitted_from_diagnostics(
    model: str, app_logs: ApplicationLogs,
) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["model"] == model
        return httpx.Response(200, json={"message": {"content": "Olá"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        provider = OllamaProvider(Settings(ollama_model=model), client)
        assert await provider.generate_response("Olá") == "Olá"

    [event] = app_logs.events()
    assert event["model"] is None
    assert _PROVIDER_MEASUREMENTS.isdisjoint(event)
    assert model not in app_logs.getvalue()


async def test_generate_response_sends_configured_request() -> None:
    settings = Settings.model_validate(
        {
            "ollama_base_url": "http://localhost:12345/",
            "ollama_model": "custom:tag",
            "ollama_timeout_seconds": 12.5,
            "ollama_max_output_tokens": 42,
            "ollama_context_window": 2048,
            "ollama_temperature": 0.75,
        }
    )

    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://localhost:12345/api/chat"
        assert request.extensions["timeout"] == dict.fromkeys(
            ("connect", "read", "write", "pool"), 12.5
        )
        payload = json.loads(request.content)
        assert payload == {
            "model": "custom:tag",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Onde está meu pedido?"},
            ],
            "stream": False,
            "think": False,
            "options": {"num_predict": 42, "num_ctx": 2048, "temperature": 0.75},
        }
        system_prompt = payload["messages"][0]["content"]
        assert "mesmo que o cliente informe o número do pedido" in system_prompt
        assert "Não peça números de pedido nem dados pessoais" in system_prompt
        assert "sem inventar canais ou dados de contato" in system_prompt
        assert (
            "Você não pode navegar na internet nem localizar ou verificar sites, links, "
            "dados de contato ou canais de atendimento específicos de lojas."
        ) in system_prompt
        assert "Explique como o próprio cliente pode encontrar esse canal." in system_prompt
        assert "Não ofereça pesquisar, localizar ou verificar links" in system_prompt
        return httpx.Response(
            200,
            json={
                "message": {"content": "  Como posso ajudar?  "},
                "done": True,
                "done_reason": "stop",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        provider: LLMProvider = OllamaProvider(settings, client)

        assert await provider.generate_response("Onde está meu pedido?") == "Como posso ajudar?"
        assert not client.is_closed


@pytest.mark.parametrize(
    ("error_type", "expected_error", "outcome"),
    [
        (httpx.ConnectError, OllamaConnectionError, "connection_failure"),
        (httpx.ReadTimeout, OllamaTimeoutError, "http_timeout"),
    ],
)
async def test_generation_transport_failure_is_sanitized_and_not_retried(
    error_type: type[httpx.TransportError],
    expected_error: type[OllamaConnectionError | OllamaTimeoutError],
    outcome: str,
    app_logs: ApplicationLogs,
) -> None:
    attempts = 0

    def handle_request(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise error_type("private transport details", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(expected_error) as error:
            await OllamaProvider(Settings(), client).generate_response("Olá")

    assert attempts == 1
    assert "private transport details" not in str(error.value)
    [event] = app_logs.events("inference_attempt")
    assert event["provider"] == "ollama"
    assert event["state"] == "failed"
    assert event["outcome"] == outcome
    assert event["request_id"] is None and event["remaining_ms"] is None
    assert event["http_duration_ms"] >= 0
    assert _PROVIDER_MEASUREMENTS.isdisjoint(event)
    assert "private transport details" not in app_logs.getvalue()


async def test_invalid_response_diagnostics_do_not_log_payloads(app_logs: ApplicationLogs) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"invalid body private-prompt-and-trace")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError):
            await OllamaProvider(Settings(), client).generate_response("private-customer-message")

    [event] = app_logs.events("inference_attempt")
    assert event["provider"] == "ollama"
    assert event["state"] == "failed"
    assert event["outcome"] == "invalid_response"
    assert "private-prompt-and-trace" not in app_logs.getvalue()
    assert "private-customer-message" not in app_logs.getvalue()


async def test_non_string_completion_reason_remains_invalid_chat_metadata(
    app_logs: ApplicationLogs,
) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"message": {"content": "Olá"}, "done_reason": True, "eval_count": 3}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError, match="invalid completion metadata"):
            await OllamaProvider(Settings(), client).generate_response("Olá")

    [event] = app_logs.events("inference_attempt")
    assert event["outcome"] == "invalid_response"
    assert _PROVIDER_MEASUREMENTS.isdisjoint(event)


@pytest.mark.parametrize("status_code", [307, 500])
async def test_unsuccessful_http_status_is_rejected(status_code: int) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(
            status_code,
            headers={"Location": "/other"},
            text="private response body",
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle_request), follow_redirects=True
    ) as client:
        with pytest.raises(OllamaHTTPError) as error:
            await OllamaProvider(Settings(), client).generate_response("Olá")

    assert "private response body" not in str(error.value)
    assert "127.0.0.1" not in str(error.value)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"invalid JSON", id="invalid-json"),
        pytest.param(b"[]", id="invalid-root"),
        pytest.param(b"{}", id="missing-message"),
        pytest.param(b'{"message": null}', id="invalid-message"),
        pytest.param(b'{"message": {}}', id="missing-content"),
        pytest.param(b'{"message": {"content": 123}}', id="invalid-content"),
        pytest.param(b'{"message": {"content": ""}}', id="empty-content"),
        pytest.param(b'{"message": {"content": "   "}}', id="blank-content"),
        pytest.param(b'{"message": {"content": "<think>internal"}}', id="open-thinking-tag"),
        pytest.param(
            b'{"message": {"content": "internal</think>\\n\\nPara"}}',
            id="orphaned-closing-thinking-tag",
        ),
    ],
)
async def test_invalid_model_response_is_rejected(body: bytes) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError):
            await OllamaProvider(Settings(), client).generate_response("Olá")


@pytest.mark.parametrize(
    "completion",
    [
        pytest.param({"done": True, "done_reason": "length"}, id="output-token-limit"),
        pytest.param({"done": False}, id="generation-not-finished"),
    ],
)
async def test_incomplete_model_response_is_rejected(
    completion: dict[str, bool | str], app_logs: ApplicationLogs,
) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"content": "Informe o número do pedido."},
                "eval_count": 20,
                "eval_duration": 10_000_000,
                **completion,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError, match="incomplete response"):
            await OllamaProvider(Settings(), client).generate_response("Olá")

    [event] = app_logs.events()
    assert event["state"] == "failed" and event["outcome"] == "invalid_response"
    assert _PROVIDER_MEASUREMENTS.isdisjoint(event)


async def test_provider_closes_a_client_it_creates(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "Olá!"}})

    owned_client = httpx.AsyncClient(transport=httpx.MockTransport(handle_request))

    def create_client(*, trust_env: bool) -> httpx.AsyncClient:
        assert not trust_env
        return owned_client

    monkeypatch.setattr(httpx, "AsyncClient", create_client)

    assert await OllamaProvider(Settings()).generate_response("Olá") == "Olá!"
    assert owned_client.is_closed
