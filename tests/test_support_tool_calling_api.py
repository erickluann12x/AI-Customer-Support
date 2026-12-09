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
    ("order_id", "tool_result", "final_text"),
    [
        pytest.param(
            123,
            {
                "order_id": 123,
                "found": True,
                "status": "Em transporte",
                "estimated_delivery": "2026-12-08",
            },
            "O pedido está em transporte. A estimativa de entrega é 08/12/2026.",
            id="found",
        ),
        pytest.param(
            999,
            {"order_id": 999, "found": False},
            "O pedido não foi encontrado nos dados da demonstração.",
            id="not-found",
        ),
        pytest.param(
            789,
            {"order_id": 789, "found": True, "status": "Entregue", "estimated_delivery": None},
            "O pedido consta como entregue. Não há previsão de entrega disponível.",
            id="no-estimate",
        ),
    ],
)
def test_enabled_api_propagates_synthetic_tool_results(
    order_id: int, tool_result: JsonObject, final_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool_call: JsonObject = {
        "id": "lookup",
        "function": {"name": "get_order_status", "arguments": {"order_id": order_id}},
    }
    assistant_message: JsonObject = {
        "role": "assistant",
        "content": "Vou consultar.",
        "tool_calls": [tool_call],
    }
    transport_handler = Mock(
        side_effect=[
            httpx.Response(200, json={"message": assistant_message}),
            httpx.Response(200, json={"message": {"content": final_text}}),
        ]
    )
    message = f"Qual é o status do pedido {order_id}?"

    with httpx.Client(transport=httpx.MockTransport(transport_handler)) as ollama_client:
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        with TestClient(app) as client:
            response = client.post(SUPPORT_URL, json={"message": f" \t{message}\n "})

    assert response.status_code == 200
    assert response.json() == {"response": final_text}
    first, second = [
        json.loads(request.args[0].content) for request in transport_handler.call_args_list
    ]
    assert TOOL_AWARE_SYSTEM_PROMPT != SYSTEM_PROMPT
    assert first["messages"] == [
        {"role": "system", "content": TOOL_AWARE_SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    assert first["tools"] == second["tools"] == registry.get_tool_definitions()
    assert second["messages"][:-1] == [*first["messages"], assistant_message]
    tool_message = second["messages"][-1]
    assert {**tool_message, "content": json.loads(tool_message["content"])} == {
        "role": "tool",
        "tool_name": "get_order_status",
        "tool_call_id": "lookup",
        "content": tool_result,
    }


def test_enabled_api_returns_direct_text_without_tool_execution(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider.chat.return_value = ChatResponse("  Como posso ajudar? \n")
    execute_tool = Mock()
    monkeypatch.setattr(registry, "execute_tool", execute_tool)

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": "Olá!"})

    assert response.status_code == 200
    assert response.json() == {"response": "Como posso ajudar?"}
    provider.chat.assert_called_once_with(
        (ChatMessage("system", TOOL_AWARE_SYSTEM_PROMPT), ChatMessage("user", "Olá!")),
        tools=registry.get_tool_definitions(),
    )
    execute_tool.assert_not_called()
    provider.generate_response.assert_not_called()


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


def test_enabled_api_returns_safe_503_for_ollama_failure_after_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assistant_message: JsonObject = {
        "content": "",
        "tool_calls": [
            {"function": {"name": "get_order_status", "arguments": {"order_id": 123}}}
        ],
    }
    transport_handler = Mock(
        side_effect=[
            httpx.Response(200, json={"message": assistant_message}),
            httpx.Response(500, json={"error": "internal provider body"}),
        ]
    )

    with httpx.Client(transport=httpx.MockTransport(transport_handler)) as ollama_client:
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        with TestClient(app) as client:
            response = client.post(SUPPORT_URL, json={"message": "Pedido 123"})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    assert transport_handler.call_count == 2


@pytest.mark.parametrize("content", ["", " \n\t ", "<THINK>internal trace</THINK>Olá"])
def test_enabled_api_returns_safe_503_for_unusable_final_text(content: str, provider: Mock) -> None:
    provider.chat.return_value = ChatResponse(content)

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": "Olá!"})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    provider.chat.assert_called_once()
    provider.generate_response.assert_not_called()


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
        response = client.post(SUPPORT_URL, json={"message": "Consulte os pedidos 123, 456 e 789."})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    provider.chat.assert_called_once()
    provider.generate_response.assert_not_called()
    execute_tool.assert_not_called()


def test_enabled_api_returns_safe_503_at_chat_call_limit(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute_tool = Mock(wraps=registry.execute_tool)
    monkeypatch.setattr(registry, "execute_tool", execute_tool)
    provider.chat.side_effect = [
        ChatResponse("", (ToolCall("get_order_status", {"order_id": order_id}),))
        for order_id in (123, 456, 789)
    ]

    with TestClient(app) as client:
        response = client.post(SUPPORT_URL, json={"message": "Consulte os pedidos 123, 456 e 789."})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE_RESPONSE
    assert provider.chat.call_count == 3
    provider.generate_response.assert_not_called()
    assert execute_tool.call_args_list == [
        call("get_order_status", {"order_id": 123}),
        call("get_order_status", {"order_id": 456}),
    ]


def test_enabled_api_does_not_translate_unexpected_tool_errors(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider.chat.return_value = ChatResponse("", (ToolCall("get_order_status", {"order_id": 123}),))
    monkeypatch.setattr(registry, "execute_tool", Mock(side_effect=RuntimeError("unexpected error")))

    with TestClient(app) as client, pytest.raises(RuntimeError, match="unexpected error"):
        client.post(SUPPORT_URL, json={"message": "Pedido 123"})

    provider.chat.assert_called_once()
    provider.generate_response.assert_not_called()


def test_enabled_api_starts_each_request_with_fresh_history(provider: Mock) -> None:
    provider.chat.side_effect = [
        ChatResponse("", (ToolCall("get_order_status", {"order_id": 123}),)),
        ChatResponse("O pedido está em transporte."),
        ChatResponse("Como posso ajudar?"),
    ]

    with TestClient(app) as client:
        first = client.post(SUPPORT_URL, json={"message": "Pedido 123"})
        second = client.post(SUPPORT_URL, json={"message": "Olá!"})

    assert first.status_code == second.status_code == 200
    assert first.json() == {"response": "O pedido está em transporte."}
    assert second.json() == {"response": "Como posso ajudar?"}
    initial_history, followup_history, next_request_history = [
        request.args[0] for request in provider.chat.call_args_list
    ]
    system = ChatMessage("system", TOOL_AWARE_SYSTEM_PROMPT)
    assert initial_history == (system, ChatMessage("user", "Pedido 123"))
    assert followup_history[:2] == initial_history
    assert next_request_history == (system, ChatMessage("user", "Olá!"))
