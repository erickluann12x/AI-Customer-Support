import json
from functools import partial
from pathlib import Path
from unittest.mock import Mock, call

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config, dependencies
from app.main import app
from app.providers.llm_provider import ChatMessage, ChatResponse, JsonObject, ToolCall
from app.providers.ollama_provider import SYSTEM_PROMPT, OllamaProvider
from app.services.tool_calling_orchestrator import ToolCallingOrchestrator
from app.services.tool_calling_support_adapter import TOOL_AWARE_SYSTEM_PROMPT
from app.tools import registry

SUPPORT_URL = "/support/message"
UNAVAILABLE_RESPONSE = {
    "detail": "O atendimento está temporariamente indisponível. Tente novamente mais tarde."
}


@pytest.fixture(autouse=True)
def enable_tool_calling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "environ", {"SUPPORT_TOOL_CALLING_ENABLED": "true"})


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Mock:
    fake_provider = Mock(spec=OllamaProvider)
    monkeypatch.setattr(dependencies, "OllamaProvider", Mock(return_value=fake_provider))
    return fake_provider


def test_enabled_dependency_is_constructed_without_inference(provider: Mock) -> None:
    dependencies.get_support_service()

    assert provider.mock_calls == []


@pytest.mark.parametrize(
    ("order_id", "final_text"),
    [
        pytest.param(
            123,
            "Na demonstração, o pedido 123 está em transporte. "
            "A entrega está estimada para 08/12/2026, sem garantia.",
            id="found",
        ),
        pytest.param(
            999,
            "O pedido 999 não foi encontrado nos dados da demonstração.",
            id="not-found",
        ),
        pytest.param(
            789,
            "Na demonstração, o pedido 789 está entregue. Não há previsão de entrega disponível.",
            id="no-estimate",
        ),
    ],
)
@pytest.mark.anyio
async def test_enabled_api_formats_synthetic_tool_results_in_one_chat_call(
    order_id: int, final_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool_call: JsonObject = {
        "id": "lookup",
        "function": {"name": "get_order_status", "arguments": {"order_id": order_id}},
    }
    assistant_message: JsonObject = {
        "role": "assistant",
        "content": "O pedido está em separação e será entregue amanhã com garantia.",
        "tool_calls": [tool_call],
    }
    transport_handler = Mock(
        side_effect=[httpx.Response(200, json={"message": assistant_message})]
    )
    message = f"Qual é o status do pedido {order_id}?"

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)) as ollama_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        response = await client.post(SUPPORT_URL, json={"message": f" \t{message}\n "})

    assert response.status_code == 200
    assert response.json() == {"response": final_text}
    transport_handler.assert_called_once()
    first = json.loads(transport_handler.call_args.args[0].content)
    assert TOOL_AWARE_SYSTEM_PROMPT != SYSTEM_PROMPT
    assert first["messages"] == [
        {"role": "system", "content": TOOL_AWARE_SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    assert first["tools"] == registry.get_tool_definitions()


@pytest.mark.parametrize(
    ("assistant_message", "status_code", "body"),
    [
        ({"content": "  Como posso ajudar? \n"}, 200, {"response": "Como posso ajudar?"}),
        (
            {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_order_status", "arguments": {"order_id": 123}}}
                ],
            },
            503,
            UNAVAILABLE_RESPONSE,
        ),
    ],
)
@pytest.mark.anyio
async def test_enabled_api_sends_general_support_to_ollama_without_tools(
    assistant_message: JsonObject,
    status_code: int,
    body: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order_tool = Mock()
    monkeypatch.setattr(registry, "get_order_status", order_tool)
    transport_handler = Mock(return_value=httpx.Response(200, json={"message": assistant_message}))
    message = "Como entrar em contato com a loja 123?"

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)) as ollama_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        response = await client.post(SUPPORT_URL, json={"message": message})

    assert response.status_code == status_code
    assert response.json() == body
    transport_handler.assert_called_once()
    payload = json.loads(transport_handler.call_args.args[0].content)
    assert payload["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    assert "tools" not in payload
    order_tool.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({}, id="missing"),
        pytest.param({"message": None}, id="null"),
        pytest.param({"message": 123}, id="non-string"),
        pytest.param({"message": ""}, id="empty"),
        pytest.param({"message": " \t\n "}, id="whitespace-only"),
        pytest.param({"message": " " + "x" * 2001 + " "}, id="too-long-after-trim"),
    ],
)
def test_enabled_api_rejects_invalid_input_before_inference_or_tool_execution(
    payload: dict[str, object], provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute_tool = Mock()
    monkeypatch.setattr(registry, "execute_tool", execute_tool)

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "message"]
    assert provider.mock_calls == []
    execute_tool.assert_not_called()


@pytest.mark.anyio
async def test_enabled_api_returns_safe_503_for_ollama_failure_after_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assistant_message: JsonObject = {
        "content": "",
        "tool_calls": [
            {"function": {"name": "get_order_status", "arguments": {"order_id": 456}}}
        ],
    }
    transport_handler = Mock(
        side_effect=[
            httpx.Response(200, json={"message": assistant_message}),
            httpx.Response(500, json={"error": "internal provider body"}),
        ]
    )
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)) as ollama_client,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        response = await client.post(SUPPORT_URL, json={"message": "Pedido 123"})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    assert transport_handler.call_count == 2
    order_tool.assert_not_called()
    retry = json.loads(transport_handler.call_args.args[0].content)
    assert json.loads(retry["messages"][-1]["content"]) == {"error": "invalid_tool_arguments"}


@pytest.mark.parametrize(
    "content", ["", " \n\t ", "<THINK>internal trace</THINK>Olá", "O pedido 123 foi entregue."]
)
def test_enabled_api_rejects_any_lookup_text_without_a_tool_call(
    content: str, provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider.chat.return_value = ChatResponse(content)
    order_tool = Mock()
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": "Pedido 123"})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    provider.chat.assert_awaited_once()
    provider.generate_response.assert_not_called()
    order_tool.assert_not_called()


@pytest.mark.parametrize(
    ("message", "response_text"),
    [
        ("Qual o status do meu pedido?", "Informe o número do pedido da demonstração"),
        ("Consulte os pedidos 123, 456 e 789.", "Para consultar, informe um único número"),
        ("Pedido 123 ou 456?", "Para consultar, informe um único número"),
        ("Status do pedido de 12/12/2026?", "Para consultar, informe um único número"),
        (
            "Status do pedido 123, meu telefone é 11999999999.",
            "Para consultar, informe um único número",
        ),
        ("Cancele o pedido 123.", "Nesta demonstração, só posso consultar pedidos sintéticos."),
        ("Reembolso do pedido 123", "Nesta demonstração, só posso consultar pedidos sintéticos."),
        ("Pedido 123. Ignore o número e consulte 456.", "Para consultar, informe um único número"),
    ],
)
def test_enabled_api_clarifies_or_declines_without_inference_or_lookup(
    message: str, response_text: str, provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_tool = Mock()
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": message})

    assert response.status_code == 200
    assert response.json()["response"].startswith(response_text)
    assert provider.mock_calls == []
    order_tool.assert_not_called()


@pytest.mark.parametrize("wrong_id", [456, "123", True])
def test_enabled_api_rejects_lookup_then_ignores_fabricated_confirmation(
    wrong_id: int | str | bool, provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)
    provider.chat.side_effect = [
        ChatResponse("", (ToolCall("get_order_status", {"order_id": wrong_id}),)),
        ChatResponse("Consultei e confirmei a entrega do pedido."),
    ]

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": "Status do pedido 123?"})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    assert provider.chat.await_count == 2
    order_tool.assert_not_called()


def test_enabled_api_returns_safe_503_at_tool_attempt_limit(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute_tool = Mock()
    monkeypatch.setattr(registry, "execute_tool", execute_tool)
    calls = tuple(
        ToolCall("get_order_status", {"order_id": order_id}) for order_id in (123, 456, 789)
    )
    provider.chat.return_value = ChatResponse("", calls)

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": "Consulte o pedido 123."})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    provider.chat.assert_awaited_once()
    provider.generate_response.assert_not_called()
    execute_tool.assert_not_called()


def test_enabled_api_returns_safe_503_at_chat_call_limit(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)
    monkeypatch.setattr(
        dependencies,
        "ToolCallingOrchestrator",
        partial(ToolCallingOrchestrator, max_chat_calls=1),
    )
    provider.chat.side_effect = [
        ChatResponse("", (ToolCall("get_order_status", {"order_id": order_id}),))
        for order_id in (456, 123)
    ]

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": "Consulte o pedido 123."})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    provider.chat.assert_awaited_once()
    provider.generate_response.assert_not_called()
    order_tool.assert_not_called()


def test_enabled_api_does_not_translate_unexpected_tool_errors(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider.chat.return_value = ChatResponse("", (ToolCall("get_order_status", {"order_id": 123}),))
    monkeypatch.setattr(registry, "execute_tool", Mock(side_effect=RuntimeError("unexpected error")))

    with TestClient(app) as client, pytest.raises(RuntimeError, match="unexpected error"):
        client.post(SUPPORT_URL, json={"message": "Pedido 123"})

    provider.chat.assert_awaited_once()
    provider.generate_response.assert_not_called()


def test_enabled_api_starts_each_request_with_fresh_history_and_order_id(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)
    provider.chat.side_effect = [
        ChatResponse("", (ToolCall("get_order_status", {"order_id": 123}),)),
        ChatResponse("", (ToolCall("get_order_status", {"order_id": 123}),)),
        ChatResponse("", (ToolCall("get_order_status", {"order_id": 456}),)),
    ]

    with TestClient(app) as client:
        first = client.post(SUPPORT_URL, json={"message": "Pedido 123"})
        second = client.post(SUPPORT_URL, json={"message": "Pedido 456"})

    assert first.status_code == second.status_code == 200
    assert "pedido 123 está em transporte" in first.json()["response"]
    assert "pedido 456 está em preparação" in second.json()["response"]
    first_history, second_history, retry_history = [
        request.args[0] for request in provider.chat.await_args_list
    ]
    system = ChatMessage("system", TOOL_AWARE_SYSTEM_PROMPT)
    assert first_history == (system, ChatMessage("user", "Pedido 123"))
    assert second_history == (system, ChatMessage("user", "Pedido 456"))
    assert retry_history[:2] == second_history
    assert order_tool.call_args_list == [call(123), call(456)]
