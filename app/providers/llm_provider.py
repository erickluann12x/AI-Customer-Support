from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

type JsonValue = str | int | float | bool | None | list[JsonValue] | JsonObject
type JsonObject = dict[str, JsonValue]
type ChatRole = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: JsonObject
    index: int | None = None
    id: str | None = None


@dataclass(frozen=True)
class ChatMessage:
    """Use text for conversation roles and a JSON value for a tool result."""

    role: ChatRole
    content: JsonValue = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_name: str | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ChatResponse:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()


class LLMProviderError(RuntimeError):
    """An expected failure while generating a response."""


class LLMProvider(Protocol):
    def generate_response(self, message: str) -> str: ...


class ChatProvider(Protocol):
    def chat(
        self, messages: Sequence[ChatMessage], tools: Sequence[JsonObject] | None = None
    ) -> ChatResponse: ...
