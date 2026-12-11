from collections.abc import Sequence

from app.providers.llm_provider import ChatMessage, ChatProvider, JsonObject
from app.request_deadline import RequestDeadline
from app.tools import registry
from app.tools.order_tool import OrderStatusResult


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
        deadline.check()
        history = list(messages)
        tools = registry.get_tool_definitions()
        remaining_tool_attempts = self._max_tool_attempts

        for _ in range(self._max_chat_calls):
            deadline.check()
            response = await self._provider.chat(tuple(history), tools=tools, deadline=deadline)
            deadline.check()
            if not response.tool_calls:
                raise ToolCallingError("The chat provider did not complete the order lookup.")

            if len(response.tool_calls) > remaining_tool_attempts:
                raise ExecutionLimitExceededError("Tool call attempt limit exceeded.")
            remaining_tool_attempts -= len(response.tool_calls)

            history.append(
                ChatMessage("assistant", response.content, tool_calls=response.tool_calls)
            )
            for call in response.tool_calls:
                deadline.check()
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
                    return result

                # The provider serializes this JSON value at the transport boundary.
                history.append(
                    ChatMessage("tool", rejection, tool_name=call.name, tool_call_id=call.id)
                )

            deadline.check()
            if remaining_tool_attempts == 0:
                raise ExecutionLimitExceededError("Tool call attempt limit exceeded.")

        raise ExecutionLimitExceededError("Chat provider call limit exceeded.")
