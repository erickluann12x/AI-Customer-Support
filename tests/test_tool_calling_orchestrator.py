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
from app.request_deadline import RequestDeadline
from app.services import tool_calling_orchestrator
from app.services.tool_calling_orchestrator import (
    ExecutionLimitExceededError,
    ToolCallingError,
    ToolCallingOrchestrator,
)
from app.tools import registry
from tests.conftest import ApplicationLogs

pytestmark = pytest.mark.anyio


class FakeChatProvider:
    def __init__(self, *responses: ChatResponse | LLMProviderError) -> None:
        self._responses = iter(responses)
        self.calls: list[tuple[tuple[ChatMessage, ...], Sequence[JsonObject] | None]] = []

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[JsonObject] | None = None,
        *,
        deadline: RequestDeadline | None = None,
    ) -> ChatResponse:
        self.calls.append((tuple(messages), tools))
        response = next(self._responses)
        if isinstance(response, LLMProviderError):
            raise response
        return response


async def test_returns_tool_result_and_advertises_registered_tools(
    active_deadline: RequestDeadline,
) -> None:
    messages = (ChatMessage("user", "Pedido 123"),)
    order_call = ToolCall("get_order_status", {"order_id": 123}, index=0, id="call-123")
    provider = FakeChatProvider(ChatResponse("Vou consultar.", (order_call,)))

    result = await ToolCallingOrchestrator(provider).run(
        messages, expected_order_id=123, deadline=active_deadline
    )

    assert result == {
        "order_id": 123,
        "found": True,
        "status": "Em transporte",
        "estimated_delivery": "2026-12-08",
    }
    assert provider.calls == [(messages, registry.get_tool_definitions())]


@pytest.mark.parametrize("identifiers", [(999, 789), (789, 999), (789, 789)])
async def test_batch_dispatches_only_one_matching_lookup(
    identifiers: tuple[int, int],
    monkeypatch: pytest.MonkeyPatch,
    active_deadline: RequestDeadline,
    app_logs: ApplicationLogs,
) -> None:
    messages = (ChatMessage("user", "Pedido 789"),)
    calls = (
        ToolCall("get_order_status", {"order_id": identifiers[0]}, index=1, id="first"),
        ToolCall("get_order_status", {"order_id": identifiers[1]}, index=0),
    )
    provider = FakeChatProvider(ChatResponse("", calls))
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    result = await ToolCallingOrchestrator(provider).run(
        messages, expected_order_id=789, deadline=active_deadline
    )

    assert result == {
        "order_id": 789,
        "found": True,
        "status": "Entregue",
        "estimated_delivery": None,
    }
    assert provider.calls == [(messages, registry.get_tool_definitions())]
    order_tool.assert_called_once_with(789)
    [agent] = app_logs.events("agent_execution")
    processed = 1 if identifiers[0] == 789 else 2
    assert agent["chat_calls"] == 1
    assert agent["tool_attempts_charged"] == 2
    assert agent["tool_attempts_processed"] == processed
    assert agent["tool_attempts_blocked"] == 0
    assert agent["outcome"] == "grounded_result"
    assert len(app_logs.events("tool_attempt")) == processed


@pytest.mark.parametrize(
    ("name", "arguments", "error_code"),
    [
        ("app.tools.order_tool.get_order_status", {"order_id": 123}, "unknown_tool"),
        ("get_order_status", {"order_id": "invalid fixture"}, "invalid_tool_arguments"),
        ("get_order_status", {"order_id": 456}, "invalid_tool_arguments"),
    ],
)
async def test_expected_tool_rejection_is_safe_and_model_can_correct_it(
    name: str,
    arguments: JsonObject,
    error_code: str,
    monkeypatch: pytest.MonkeyPatch,
    active_deadline: RequestDeadline,
    app_logs: ApplicationLogs,
) -> None:
    readings = iter((10.0, 10.125))
    monkeypatch.setattr(tool_calling_orchestrator, "perf_counter", lambda: next(readings))
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)
    rejected = ToolCall(name, arguments, id="rejected")
    corrected = ToolCall("get_order_status", {"order_id": 123}, id="corrected")
    provider = FakeChatProvider(
        ChatResponse("", (rejected,)),
        ChatResponse("", (corrected,)),
    )

    result = await ToolCallingOrchestrator(provider).run(
        [], expected_order_id=123, deadline=active_deadline
    )

    assert result["status"] == "Em transporte"
    assert provider.calls[1][0] == (
        ChatMessage("assistant", "", tool_calls=(rejected,)),
        ChatMessage("tool", {"error": error_code}, tool_name=name, tool_call_id="rejected"),
    )
    assert len(provider.calls) == 2
    order_tool.assert_called_once_with(123)
    rejected_event, successful_event, agent = app_logs.events()
    assert rejected_event["event"] == successful_event["event"] == "tool_attempt"
    assert rejected_event["outcome"] in {"unknown_tool", "invalid_arguments", "contextual_mismatch"}
    assert successful_event["outcome"] == "success"
    assert agent["event"] == "agent_execution" and agent["outcome"] == "grounded_result"
    assert agent["chat_calls"] == agent["tool_attempts_charged"] == agent["tool_attempts_processed"] == 2
    assert agent["tool_attempts_blocked"] == 0
    assert agent["duration_ms"] == 125


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        pytest.param("get_order_status", {"order_id": 789}, id="valid-but-mismatched"),
        pytest.param("get_order_status", {}, id="invalid-arguments"),
        pytest.param("unknown_tool", {}, id="unknown-tool"),
    ],
)
async def test_attempt_counts_and_oversized_followup_batch_is_rejected_before_dispatch(
    name: str,
    arguments: JsonObject,
    monkeypatch: pytest.MonkeyPatch,
    active_deadline: RequestDeadline,
    app_logs: ApplicationLogs,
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
        await ToolCallingOrchestrator(provider).run(
            [], expected_order_id=123, deadline=active_deadline
        )

    execute_tool.assert_called_once_with(name, arguments, expected_order_id=123)
    assert len(provider.calls) == 2
    rejected, agent = app_logs.events()
    assert rejected["event"] == "tool_attempt"
    assert agent["event"] == "agent_execution" and agent["outcome"] == "execution_limit_exceeded"
    assert agent["chat_calls"] == 2
    assert agent["tool_attempts_charged"] == agent["tool_attempts_processed"] == 1
    assert agent["tool_attempts_blocked"] == 2


async def test_chat_call_limit_ends_failed_lookup_even_with_tool_budget(
    monkeypatch: pytest.MonkeyPatch,
    active_deadline: RequestDeadline,
    app_logs: ApplicationLogs,
) -> None:
    execute_tool = Mock(wraps=registry.execute_tool)
    monkeypatch.setattr(registry, "execute_tool", execute_tool)
    requests = [
        ChatResponse("Texto intermediário.", (ToolCall("get_order_status", {"order_id": order_id}),))
        for order_id in (999, 456, 789, 123)
    ]
    provider = FakeChatProvider(*requests)

    with pytest.raises(ExecutionLimitExceededError, match="Chat provider call limit"):
        await ToolCallingOrchestrator(provider, max_tool_attempts=4).run(
            [], expected_order_id=123, deadline=active_deadline
        )

    assert len(provider.calls) == 3
    assert execute_tool.call_args_list == [
        call("get_order_status", {"order_id": 999}, expected_order_id=123),
        call("get_order_status", {"order_id": 456}, expected_order_id=123),
        call("get_order_status", {"order_id": 789}, expected_order_id=123),
    ]
    [agent] = app_logs.events("agent_execution")
    assert agent["outcome"] == "execution_limit_exceeded"
    assert agent["chat_calls"] == agent["tool_attempts_charged"] == agent["tool_attempts_processed"] == 3
    assert agent["tool_attempts_blocked"] == 0


async def test_single_allowed_chat_call_can_finish_with_a_valid_lookup(
    active_deadline: RequestDeadline,
) -> None:
    order_call = ToolCall("get_order_status", {"order_id": 123})
    provider = FakeChatProvider(ChatResponse("", (order_call,)))

    result = await ToolCallingOrchestrator(provider, max_chat_calls=1).run(
        [], expected_order_id=123, deadline=active_deadline
    )

    assert result["order_id"] == 123
    assert len(provider.calls) == 1


async def test_rejections_stop_chat_when_the_attempt_budget_is_exhausted(
    monkeypatch: pytest.MonkeyPatch,
    active_deadline: RequestDeadline,
) -> None:
    rejected = ToolCall("get_order_status", {"order_id": 456})
    corrected = ToolCall("get_order_status", {"order_id": 123})
    provider = FakeChatProvider(
        ChatResponse("", (rejected,)), ChatResponse("", (rejected,)), ChatResponse("", (corrected,))
    )
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    with pytest.raises(ExecutionLimitExceededError, match="Tool call attempt limit"):
        await ToolCallingOrchestrator(provider).run(
            [], expected_order_id=123, deadline=active_deadline
        )

    assert len(provider.calls) == 2
    order_tool.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, "2", None])
@pytest.mark.parametrize("option", ["max_chat_calls", "max_tool_attempts"])
def test_rejects_non_positive_or_non_integer_limits(option: str, limit: int) -> None:
    with pytest.raises(ValueError, match=option):
        ToolCallingOrchestrator(FakeChatProvider(), **{option: limit})


@pytest.mark.parametrize(
    "content", ["", " \n\t ", "<THINK>internal</THINK>Olá", "O pedido foi entregue."]
)
async def test_rejects_text_without_lookup_without_retry(
    content: str,
    active_deadline: RequestDeadline,
    app_logs: ApplicationLogs,
) -> None:
    provider = FakeChatProvider(ChatResponse(content))

    with pytest.raises(ToolCallingError, match="did not complete the order lookup"):
        await ToolCallingOrchestrator(provider).run(
            [], expected_order_id=123, deadline=active_deadline
        )

    assert len(provider.calls) == 1
    [agent] = app_logs.events()
    assert agent["event"] == "agent_execution" and agent["outcome"] == "no_valid_tool_result"
    assert agent["chat_calls"] == 1 and agent["tool_attempts_charged"] == 0


async def test_provider_error_propagates_after_a_tool_rejection(
    active_deadline: RequestDeadline,
    app_logs: ApplicationLogs,
) -> None:
    failure = LLMProviderError("provider failed")
    order_call = ToolCall("get_order_status", {"order_id": 456})
    provider = FakeChatProvider(ChatResponse("", (order_call,)), failure)

    with pytest.raises(LLMProviderError) as error:
        await ToolCallingOrchestrator(provider).run(
            [], expected_order_id=123, deadline=active_deadline
        )

    assert error.value is failure
    assert len(provider.calls) == 2
    [agent] = app_logs.events("agent_execution")
    assert agent["outcome"] == "provider_failure" and agent["chat_calls"] == 2
    assert agent["tool_attempts_charged"] == agent["tool_attempts_processed"] == 1
    assert "provider failed" not in app_logs.getvalue()


async def test_unexpected_tool_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
    active_deadline: RequestDeadline,
    app_logs: ApplicationLogs,
) -> None:
    failure = RuntimeError("unexpected tool failure")
    monkeypatch.setattr(registry, "get_order_status", Mock(side_effect=failure))
    order_call = ToolCall("get_order_status", {"order_id": 123})
    provider = FakeChatProvider(ChatResponse("", (order_call,)))

    with pytest.raises(RuntimeError) as error:
        await ToolCallingOrchestrator(provider).run(
            [], expected_order_id=123, deadline=active_deadline
        )

    assert error.value is failure
    assert len(provider.calls) == 1
    tool, agent = app_logs.events()
    assert tool["event"] == "tool_attempt" and agent["event"] == "agent_execution"
    assert tool["outcome"] == agent["outcome"] == "unexpected_error"
    assert agent["tool_attempts_charged"] == agent["tool_attempts_processed"] == 1
    assert "unexpected tool failure" not in app_logs.getvalue()


async def test_run_preserves_inputs_and_does_not_share_history_or_budgets(
    monkeypatch: pytest.MonkeyPatch,
    active_deadline: RequestDeadline,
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
        ChatResponse("", (second_call,)),
        ChatResponse("", (first_call,)),
        ChatResponse("", (second_call,)),
    )
    orchestrator = ToolCallingOrchestrator(provider, max_chat_calls=2, max_tool_attempts=2)

    first_result = await orchestrator.run(first_messages, expected_order_id=123, deadline=active_deadline)
    second_result = await orchestrator.run(second_messages, expected_order_id=456, deadline=active_deadline)

    assert first_result["status"] == "Em transporte"
    assert second_result["status"] == "Em preparação"
    assert first_messages == [ChatMessage("user", "Pedido 123")]
    assert second_messages == [ChatMessage("user", "Pedido 456")]
    assert definitions == original_definitions
    assert get_definitions.call_count == 2
    assert provider.calls[0][0] == tuple(first_messages)
    assert provider.calls[2][0] == tuple(second_messages)
    for _, tools in provider.calls:
        assert tools == original_definitions
    assert provider.calls[1][0][:-1] == (
        *first_messages, ChatMessage("assistant", "", tool_calls=(second_call,))
    )
