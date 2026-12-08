from collections.abc import Sequence
from copy import deepcopy
from unittest.mock import Mock, call

import pytest

from app.providers.llm_provider import (
    ChatMessage,
    ChatResponse,
    JsonObject,
    LLMProviderError,
    ToolCall,
)
from app.services.tool_calling_orchestrator import (
    ExecutionLimitExceededError,
    ToolCallingError,
    ToolCallingOrchestrator,
)
from app.tools import registry


class FakeChatProvider:
    def __init__(self, *responses: ChatResponse | LLMProviderError) -> None:
        self._responses = iter(responses)
        self.calls: list[tuple[tuple[ChatMessage, ...], Sequence[JsonObject] | None]] = []

    def chat(
        self, messages: Sequence[ChatMessage], tools: Sequence[JsonObject] | None = None
    ) -> ChatResponse:
        self.calls.append((tuple(messages), tools))
        response = next(self._responses)
        if isinstance(response, LLMProviderError):
            raise response
        return response


def test_returns_direct_text_and_advertises_registered_tools() -> None:
    messages = (ChatMessage("user", "Olá"),)
    provider = FakeChatProvider(ChatResponse("  Como posso ajudar? \n"))

    assert ToolCallingOrchestrator(provider).run(messages) == "Como posso ajudar?"
    assert provider.calls == [(messages, registry.get_tool_definitions())]


def test_single_tool_result_is_replayed_and_only_final_text_is_returned() -> None:
    messages = (ChatMessage("user", "Pedido 123"),)
    order_call = ToolCall("get_order_status", {"order_id": 123}, index=0, id="call-123")
    intermediate = ChatResponse("Vou consultar.", (order_call,))
    provider = FakeChatProvider(intermediate, ChatResponse("O pedido está em transporte."))

    assert ToolCallingOrchestrator(provider).run(messages) == "O pedido está em transporte."
    assert provider.calls[1][0] == (
        *messages,
        ChatMessage("assistant", intermediate.content, tool_calls=(order_call,)),
        ChatMessage(
            "tool",
            {
                "order_id": 123,
                "found": True,
                "status": "Em transporte",
                "estimated_delivery": "2026-12-08",
            },
            tool_name="get_order_status",
            tool_call_id="call-123",
        ),
    )


def test_batch_replays_calls_and_results_in_provider_order() -> None:
    messages = (ChatMessage("user", "Pedidos 999 e 789"),)
    calls = (
        ToolCall("get_order_status", {"order_id": 999}, index=1, id="call-999"),
        ToolCall("get_order_status", {"order_id": 789}, index=0),
    )
    provider = FakeChatProvider(ChatResponse("", calls), ChatResponse("Consulta concluída."))

    assert ToolCallingOrchestrator(provider).run(messages) == "Consulta concluída."
    assert provider.calls[0][0] == messages
    assert provider.calls[1][0] == (
        *messages,
        ChatMessage("assistant", "", tool_calls=calls),
        ChatMessage(
            "tool",
            {"order_id": 999, "found": False},
            tool_name="get_order_status",
            tool_call_id="call-999",
        ),
        ChatMessage(
            "tool",
            {"order_id": 789, "found": True, "status": "Entregue", "estimated_delivery": None},
            tool_name="get_order_status",
        ),
    )


@pytest.mark.parametrize(
    ("name", "arguments", "error_code"),
    [
        ("app.tools.order_tool.get_order_status", {"order_id": 123}, "unknown_tool"),
        ("get_order_status", {"order_id": "invalid fixture"}, "invalid_tool_arguments"),
    ],
)
def test_expected_tool_rejection_is_safe_and_model_can_correct_it(
    name: str, arguments: JsonObject, error_code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)
    rejected = ToolCall(name, arguments, id="rejected")
    corrected = ToolCall("get_order_status", {"order_id": 123}, id="corrected")
    provider = FakeChatProvider(
        ChatResponse("", (rejected,)),
        ChatResponse("", (corrected,)),
        ChatResponse("O pedido está em transporte."),
    )

    assert ToolCallingOrchestrator(provider).run([]) == "O pedido está em transporte."
    assert provider.calls[1][0][-1] == ChatMessage(
        "tool", {"error": error_code}, tool_name=name, tool_call_id="rejected"
    )
    assert provider.calls[2][0][:-2] == provider.calls[1][0]
    assert provider.calls[2][0][-1].tool_call_id == "corrected"
    order_tool.assert_called_once_with(123)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        pytest.param("get_order_status", {"order_id": 789}, id="valid"),
        pytest.param("get_order_status", {}, id="invalid-arguments"),
        pytest.param("unknown_tool", {}, id="unknown-tool"),
    ],
)
def test_attempt_counts_and_oversized_followup_batch_is_rejected_before_dispatch(
    name: str, arguments: JsonObject, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute_tool = Mock(wraps=registry.execute_tool)
    monkeypatch.setattr(registry, "execute_tool", execute_tool)
    first_call = ToolCall(name, arguments)
    batch = (
        ToolCall("get_order_status", {"order_id": 123}),
        ToolCall("get_order_status", {"order_id": 456}),
    )
    provider = FakeChatProvider(ChatResponse("", (first_call,)), ChatResponse("", batch))

    with pytest.raises(ExecutionLimitExceededError, match="Tool call attempt limit"):
        ToolCallingOrchestrator(provider).run([])

    execute_tool.assert_called_once_with(name, arguments)
    assert len(provider.calls) == 2


def test_chat_call_limit_blocks_tools_on_last_call_even_with_tool_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute_tool = Mock(wraps=registry.execute_tool)
    monkeypatch.setattr(registry, "execute_tool", execute_tool)
    requests = [
        ChatResponse("Texto intermediário.", (ToolCall("get_order_status", {"order_id": order_id}),))
        for order_id in (123, 456, 789)
    ]
    provider = FakeChatProvider(*requests)

    with pytest.raises(ExecutionLimitExceededError, match="Chat provider call limit"):
        ToolCallingOrchestrator(provider, max_tool_attempts=3).run([])

    assert len(provider.calls) == 3
    assert execute_tool.call_args_list == [
        call("get_order_status", {"order_id": 123}),
        call("get_order_status", {"order_id": 456}),
    ]


def test_single_allowed_chat_call_cannot_execute_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    execute_tool = Mock()
    monkeypatch.setattr(registry, "execute_tool", execute_tool)
    order_call = ToolCall("get_order_status", {"order_id": 123})
    provider = FakeChatProvider(ChatResponse("", (order_call,)))

    with pytest.raises(ExecutionLimitExceededError, match="Chat provider call limit"):
        ToolCallingOrchestrator(provider, max_chat_calls=1).run([])

    execute_tool.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, "2", None])
@pytest.mark.parametrize("option", ["max_chat_calls", "max_tool_attempts"])
def test_rejects_non_positive_or_non_integer_limits(option: str, limit: int) -> None:
    with pytest.raises(ValueError, match=option):
        ToolCallingOrchestrator(FakeChatProvider(), **{option: limit})


@pytest.mark.parametrize("content", ["", " \n\t ", "<THINK>internal</THINK>Olá"])
def test_rejects_unusable_final_text_without_retry(content: str) -> None:
    provider = FakeChatProvider(ChatResponse(content))

    with pytest.raises(ToolCallingError, match="no usable final text"):
        ToolCallingOrchestrator(provider).run([])

    assert len(provider.calls) == 1


def test_provider_error_propagates_after_a_tool_result() -> None:
    failure = LLMProviderError("provider failed")
    order_call = ToolCall("get_order_status", {"order_id": 123})
    provider = FakeChatProvider(ChatResponse("", (order_call,)), failure)

    with pytest.raises(LLMProviderError) as error:
        ToolCallingOrchestrator(provider).run([])

    assert error.value is failure
    assert len(provider.calls) == 2


def test_unexpected_tool_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    failure = RuntimeError("unexpected tool failure")
    monkeypatch.setattr(registry, "get_order_status", Mock(side_effect=failure))
    order_call = ToolCall("get_order_status", {"order_id": 123})
    provider = FakeChatProvider(ChatResponse("", (order_call,)))

    with pytest.raises(RuntimeError) as error:
        ToolCallingOrchestrator(provider).run([])

    assert error.value is failure
    assert len(provider.calls) == 1


def test_run_preserves_inputs_and_does_not_share_history_or_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_messages = [ChatMessage("user", "Pedido 123")]
    second_messages = [ChatMessage("user", "Pedido 456")]
    first_call = ToolCall("get_order_status", {"order_id": 123})
    second_call = ToolCall("get_order_status", {"order_id": 456})
    definitions = registry.get_tool_definitions()
    original_definitions = deepcopy(definitions)
    get_definitions = Mock(return_value=definitions)
    monkeypatch.setattr(registry, "get_tool_definitions", get_definitions)
    provider = FakeChatProvider(
        ChatResponse("", (first_call,)),
        ChatResponse("Em transporte."),
        ChatResponse("", (second_call,)),
        ChatResponse("Em preparação."),
    )
    orchestrator = ToolCallingOrchestrator(provider, max_chat_calls=2, max_tool_attempts=1)

    assert orchestrator.run(first_messages) == "Em transporte."
    assert orchestrator.run(second_messages) == "Em preparação."
    assert first_messages == [ChatMessage("user", "Pedido 123")]
    assert second_messages == [ChatMessage("user", "Pedido 456")]
    assert definitions == original_definitions
    assert get_definitions.call_count == 2
    assert provider.calls[0][0] == tuple(first_messages)
    assert provider.calls[2][0] == tuple(second_messages)
    for _, tools in provider.calls:
        assert tools == original_definitions
    assert provider.calls[1][0][:-1] == (
        *first_messages, ChatMessage("assistant", "", tool_calls=(first_call,))
    )
    assert provider.calls[3][0][:-1] == (
        *second_messages, ChatMessage("assistant", "", tool_calls=(second_call,))
    )
