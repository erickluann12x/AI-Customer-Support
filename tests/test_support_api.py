import json
from functools import partial
from pathlib import Path
from unittest.mock import ANY, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config, dependencies
from app.dependencies import get_support_service
from app.main import app
from app.providers.llm_provider import LLMProvider, LLMProviderError
from app.providers.ollama_provider import (
    SYSTEM_PROMPT,
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaProvider,
    OllamaResponseError,
    OllamaTimeoutError,
)
from app.services.support_service import SupportService


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock_provider = Mock(spec=LLMProvider)
    mock_provider.generate_response.return_value = "Confira o canal oficial da loja."
    service = SupportService(mock_provider)

    def override_support_service() -> SupportService:
        return service

    monkeypatch.setitem(app.dependency_overrides, get_support_service, override_support_service)
    return mock_provider


@pytest.mark.parametrize(
    "message",
    [
        pytest.param("Como entro em contato com a loja?", id="valid"),
        pytest.param(" \tComo entro em contato com a loja?\n ", id="trimmed"),
    ],
)
def test_send_message_returns_injected_provider_response(message: str, provider: Mock) -> None:
    with TestClient(app) as client:
        response = client.post("/support/message", json={"message": message})

    assert response.status_code == 200
    assert response.json() == {"response": "Confira o canal oficial da loja."}
    provider.generate_response.assert_awaited_once_with("Como entro em contato com a loja?", deadline=ANY)


def test_send_message_accepts_maximum_length_after_trimming(provider: Mock) -> None:
    message = "x" * 2000
    with TestClient(app) as client:
        response = client.post("/support/message", json={"message": f" \t{message}\n "})

    assert response.status_code == 200
    assert response.json() == {"response": "Confira o canal oficial da loja."}
    provider.generate_response.assert_awaited_once_with(message, deadline=ANY)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"message": ""}, id="empty"),
        pytest.param({"message": " \t\n "}, id="whitespace-only"),
        pytest.param({}, id="missing"),
        pytest.param({"message": None}, id="null"),
        pytest.param({"message": 123}, id="non-string"),
        pytest.param({"message": " " + "x" * 2001 + " "}, id="too-long-after-trim"),
    ],
)
def test_send_message_rejects_invalid_request(payload: dict[str, object], provider: Mock) -> None:
    with TestClient(app) as client:
        response = client.post("/support/message", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "message"]
    provider.generate_response.assert_not_called()


@pytest.mark.parametrize(
    "tool_calling_settings",
    [
        pytest.param({}, id="default"),
        pytest.param({"SUPPORT_TOOL_CALLING_ENABLED": "false"}, id="explicitly-disabled"),
    ],
)
@pytest.mark.anyio
async def test_send_message_uses_ollama_dependency_without_openai_key(
    tool_calling_settings: dict[str, str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        config, "environ", {"OLLAMA_MODEL": "qwen3:4b-instruct", **tool_calling_settings}
    )
    transport_handler = Mock(
        return_value=httpx.Response(
            200, json={"message": {"content": "Como posso ajudar?"}, "done": True}
        )
    )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)) as ollama_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        get_support_service()
        transport_handler.assert_not_called()

        response = await client.post("/support/message", json={"message": "  Olá!  "})

    assert response.status_code == 200
    assert response.json() == {"response": "Como posso ajudar?"}
    transport_handler.assert_called_once()
    request = transport_handler.call_args.args[0]
    assert str(request.url) == "http://127.0.0.1:11434/api/chat"
    payload = json.loads(request.content)
    assert payload["model"] == "qwen3:4b-instruct"
    assert payload["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Olá!"},
    ]
    assert "tools" not in payload


@pytest.mark.parametrize(
    "message", ["Status do pedido 123?", "Onde está meu pedido?", "Pedido 123 ou 456?"]
)
def test_text_only_api_declines_order_lookup_without_inference(
    message: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "environ", {})
    provider = Mock(spec=OllamaProvider)
    monkeypatch.setattr(dependencies, "OllamaProvider", Mock(return_value=provider))

    with TestClient(app) as client:
        response = client.post("/support/message", json={"message": message})

    assert response.status_code == 200
    assert response.json() == {
        "response": "Nesta demonstração, a consulta de pedidos está desativada."
    }
    assert provider.mock_calls == []


@pytest.mark.parametrize(
    "error_type",
    [LLMProviderError, OllamaConnectionError, OllamaTimeoutError, OllamaHTTPError, OllamaResponseError],
)
def test_send_message_returns_safe_503_for_provider_failure(
    error_type: type[LLMProviderError], provider: Mock
) -> None:
    provider.generate_response.side_effect = error_type(
        'http://127.0.0.1:11434/api/chat qwen3:4b {"error":"internal details"}'
    )

    with TestClient(app) as client:
        response = client.post("/support/message", json={"message": "Olá!"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "O atendimento está temporariamente indisponível. Tente novamente mais tarde."
    }


def test_send_message_does_not_translate_unexpected_errors(provider: Mock) -> None:
    provider.generate_response.side_effect = RuntimeError("unexpected error")

    with TestClient(app) as client, pytest.raises(RuntimeError, match="unexpected error"):
        client.post("/support/message", json={"message": "Olá!"})


def test_support_request_contract_in_openapi() -> None:
    with TestClient(app) as client:
        openapi = client.get("/openapi.json").json()

    request_body = openapi["paths"]["/support/message"]["post"]["requestBody"]
    schema_ref = request_body["content"]["application/json"]["schema"]["$ref"]
    schema_name = schema_ref.rsplit("/", 1)[-1]
    message = openapi["components"]["schemas"][schema_name]["properties"]["message"]

    assert message["minLength"] == 1
    assert message["maxLength"] == 2000
    description = message["description"]
    assert "whitespace is removed before length validation" in description
    assert "normalized message must contain 1 to 2000 characters" in description
    assert "2000 letters surrounded by spaces are accepted" in description


def test_support_unavailable_response_contract_in_openapi() -> None:
    with TestClient(app) as client:
        openapi = client.get("/openapi.json").json()

    responses = openapi["paths"]["/support/message"]["post"]["responses"]
    assert {"200", "422", "503"} <= responses.keys()
    unavailable = responses["503"]
    assert unavailable["description"] == "O atendimento está temporariamente indisponível."
    schema_ref = unavailable["content"]["application/json"]["schema"]["$ref"]
    schema_name = schema_ref.rsplit("/", 1)[-1]
    schema = openapi["components"]["schemas"][schema_name]
    assert schema["required"] == ["detail"]
    assert schema["properties"]["detail"]["type"] == "string"


def test_support_success_response_contract_in_openapi() -> None:
    with TestClient(app) as client:
        openapi = client.get("/openapi.json").json()

    responses = openapi["paths"]["/support/message"]["post"]["responses"]
    schema_ref = responses["200"]["content"]["application/json"]["schema"]["$ref"]
    schema_name = schema_ref.rsplit("/", 1)[-1]
    schema = openapi["components"]["schemas"][schema_name]
    assert schema["required"] == ["response"]
    assert set(schema["properties"]) == {"response"}
    assert schema["properties"]["response"]["type"] == "string"
