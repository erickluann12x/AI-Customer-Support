from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from app.request_deadline import RequestDeadline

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
    async def generate_response(
        self, message: str, *, deadline: RequestDeadline | None = None
    ) -> str: ...


class ChatProvider(Protocol):
    async def chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[JsonObject] | None = None,
        *,
        deadline: RequestDeadline | None = None,
    ) -> ChatResponse: ...


class StructuredChatProvider(Protocol):
    """Tool-free chat constrained by a caller-supplied JSON Schema."""

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        response_schema: JsonObject,
        deadline: RequestDeadline | None = None,
    ) -> ChatResponse: ...
