import json

import httpx
import pytest

from app.config import Settings
from app.providers.llm_provider import LLMProvider
from app.providers.ollama_provider import (
    SYSTEM_PROMPT,
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaProvider,
    OllamaResponseError,
)


def test_generate_response_sends_configured_request() -> None:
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

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        provider: LLMProvider = OllamaProvider(settings, client)

        assert provider.generate_response("Onde está meu pedido?") == "Como posso ajudar?"
        assert not client.is_closed


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_generation_connection_failure_is_sanitized_and_not_retried(
    error_type: type[httpx.TransportError],
) -> None:
    attempts = 0

    def handle_request(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise error_type("private transport details", request=request)

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaConnectionError) as error:
            OllamaProvider(Settings(), client).generate_response("Olá")

    assert attempts == 1
    assert "private transport details" not in str(error.value)


@pytest.mark.parametrize("status_code", [307, 500])
def test_unsuccessful_http_status_is_rejected(status_code: int) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(
            status_code,
            headers={"Location": "/other"},
            text="private response body",
        )

    with httpx.Client(
        transport=httpx.MockTransport(handle_request), follow_redirects=True
    ) as client:
        with pytest.raises(OllamaHTTPError) as error:
            OllamaProvider(Settings(), client).generate_response("Olá")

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
def test_invalid_model_response_is_rejected(body: bytes) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError):
            OllamaProvider(Settings(), client).generate_response("Olá")


@pytest.mark.parametrize(
    "completion",
    [
        pytest.param({"done": True, "done_reason": "length"}, id="output-token-limit"),
        pytest.param({"done": False}, id="generation-not-finished"),
    ],
)
def test_incomplete_model_response_is_rejected(completion: dict[str, bool | str]) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"content": "Informe o número do pedido."}, **completion},
        )

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError, match="incomplete response"):
            OllamaProvider(Settings(), client).generate_response("Olá")


def test_provider_closes_a_client_it_creates(monkeypatch: pytest.MonkeyPatch) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": "Olá!"}})

    owned_client = httpx.Client(transport=httpx.MockTransport(handle_request))

    def create_client(*, trust_env: bool) -> httpx.Client:
        assert not trust_env
        return owned_client

    monkeypatch.setattr(httpx, "Client", create_client)

    assert OllamaProvider(Settings()).generate_response("Olá") == "Olá!"
    assert owned_client.is_closed
