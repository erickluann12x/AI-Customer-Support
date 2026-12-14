import asyncio
import logging
from collections.abc import Sequence
from time import perf_counter

from app.observability import log_event
from app.providers.llm_provider import ChatMessage, ChatProvider, JsonObject, LLMProviderError
from app.request_deadline import RequestDeadline, SupportDeadlineExceededError
from app.tools import registry
from app.tools.order_tool import OrderStatusResult

logger = logging.getLogger(__name__)


class ToolCallingError(RuntimeError):
    """The orchestration could not produce a usable order lookup result."""


class ExecutionLimitExceededError(ToolCallingError):
    """The remaining execution budget cannot accommodate the requested tools."""


class ToolCallingOrchestrator:
    def __init__(
        self, provider: ChatProvider, *, max_chat_calls: int = 3, max_tool_attempts: int = 2
    ) -> None:
        for name, limit in (
            ("max_chat_calls", max_chat_calls),
            ("max_tool_attempts", max_tool_attempts),
        ):
            if type(limit) is not int or limit < 1:
                raise ValueError(f"{name} must be a positive integer.")

        self._provider = provider
        self._max_chat_calls = max_chat_calls
        self._max_tool_attempts = max_tool_attempts

    async def run(
        self, messages: Sequence[ChatMessage], *, expected_order_id: int, deadline: RequestDeadline
    ) -> OrderStatusResult:
        started = perf_counter()
        chat_calls = 0
        tool_attempts_charged = 0
        tool_attempts_processed = 0
        tool_attempts_blocked = 0
        outcome = "unexpected_error"
        try:
            deadline.check()
            history = list(messages)
            tools = registry.get_tool_definitions()

            for _ in range(self._max_chat_calls):
                deadline.check()
                chat_calls += 1
                response = await self._provider.chat(tuple(history), tools=tools, deadline=deadline)
                deadline.check()
                if not response.tool_calls:
                    outcome = "no_valid_tool_result"
                    raise ToolCallingError("The chat provider did not complete the order lookup.")

                batch_size = len(response.tool_calls)
                if tool_attempts_charged + batch_size > self._max_tool_attempts:
                    tool_attempts_blocked = batch_size
                    raise ExecutionLimitExceededError("Tool call attempt limit exceeded.")
                tool_attempts_charged += batch_size

                history.append(
                    ChatMessage("assistant", response.content, tool_calls=response.tool_calls)
                )
                for call in response.tool_calls:
                    deadline.check()
                    tool_attempts_processed += 1
                    rejection: JsonObject
                    try:
                        result = registry.execute_tool(
                            call.name, call.arguments, expected_order_id=expected_order_id
                        )
                    except registry.UnknownToolError:
                        rejection = {"error": "unknown_tool"}
                    except registry.InvalidToolArgumentsError:
                        rejection = {"error": "invalid_tool_arguments"}
                    else:
                        deadline.check()
                        outcome = "grounded_result"
                        return result

                    # The provider serializes this JSON value at the transport boundary.
                    history.append(
                        ChatMessage("tool", rejection, tool_name=call.name, tool_call_id=call.id)
                    )

                deadline.check()
                if tool_attempts_charged == self._max_tool_attempts:
                    raise ExecutionLimitExceededError("Tool call attempt limit exceeded.")

            raise ExecutionLimitExceededError("Chat provider call limit exceeded.")
        except ExecutionLimitExceededError:
            outcome = "execution_limit_exceeded"
            raise
        except LLMProviderError:
            outcome = "provider_failure"
            raise
        except SupportDeadlineExceededError:
            outcome = "deadline_exceeded"
            raise
        except asyncio.CancelledError:
            outcome = "deadline_exceeded" if deadline.timeout_expired() else "cancelled"
            raise
        finally:
            log_event(
                logger,
                "agent_execution",
                chat_calls=chat_calls,
                tool_attempts_charged=tool_attempts_charged,
                tool_attempts_processed=tool_attempts_processed,
                tool_attempts_blocked=tool_attempts_blocked,
                duration_ms=round((perf_counter() - started) * 1000, 3),
                outcome=outcome,
            )
