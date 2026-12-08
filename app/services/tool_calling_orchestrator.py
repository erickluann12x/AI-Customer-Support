from collections.abc import Sequence

from app.providers.llm_provider import ChatMessage, ChatProvider, JsonObject
from app.tools import registry


class ToolCallingError(RuntimeError):
    """The orchestration could not produce a usable final response."""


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

    def run(self, messages: Sequence[ChatMessage]) -> str:
        history = list(messages)
        tools = registry.get_tool_definitions()
        remaining_tool_attempts = self._max_tool_attempts

        for chat_calls in range(1, self._max_chat_calls + 1):
            response = self._provider.chat(tuple(history), tools=tools)
            if not response.tool_calls:
                text = response.content.strip()
                visible_text = text.lower()
                if not text or "<think>" in visible_text or "</think>" in visible_text:
                    raise ToolCallingError("The chat provider returned no usable final text.")
                return text

            if chat_calls == self._max_chat_calls:
                break
            if len(response.tool_calls) > remaining_tool_attempts:
                raise ExecutionLimitExceededError("Tool call attempt limit exceeded.")
            remaining_tool_attempts -= len(response.tool_calls)

            history.append(
                ChatMessage("assistant", response.content, tool_calls=response.tool_calls)
            )
            for call in response.tool_calls:
                result: JsonObject
                try:
                    result = dict(registry.execute_tool(call.name, call.arguments))
                except registry.UnknownToolError:
                    result = {"error": "unknown_tool"}
                except registry.InvalidToolArgumentsError:
                    result = {"error": "invalid_tool_arguments"}

                # The provider serializes this JSON value at the transport boundary.
                history.append(
                    ChatMessage("tool", result, tool_name=call.name, tool_call_id=call.id)
                )

        raise ExecutionLimitExceededError("Chat provider call limit exceeded.")
