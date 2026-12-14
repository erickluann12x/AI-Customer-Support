import logging
from collections import deque
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from json import loads
from typing import Protocol

from app.observability import JsonEventFormatter
from app.providers.llm_provider import (
    ChatMessage, ChatProvider, ChatResponse, JsonObject, LLMProvider, LLMProviderError, ToolCall,
)
from app.providers.ollama_provider import OllamaTimeoutError
from app.request_deadline import RequestDeadline

type Measurements = dict[str, str | int | float | None]


class SupportProvider(ChatProvider, LLMProvider, Protocol):
    pass


@dataclass
class ToolAttempt:
    name: str
    arguments: dict[str, int] | None
    outcome: str
    duration_ms: float | None


@dataclass
class Observation:
    http_status: int | None = None
    response: str | None = None
    request_duration_ms: float | None = None
    transport_error: str | None = None
    provider_error: str | None = None
    deadline_exceeded: bool = False
    provider_calls: int = 0
    tool_requests_proposed: int = 0
    tool_attempts: list[ToolAttempt] = field(default_factory=list)
    inference: list[Measurements] = field(default_factory=list)
    orchestration: Measurements | None = None
    unmatched_tool_event: bool = False
    pending_calls: deque[ToolCall] = field(default_factory=deque, repr=False)


class ObservedProvider:
    def __init__(self, provider: SupportProvider, observation: Observation) -> None:
        self._provider = provider
        self._observation = observation

    async def generate_response(
        self, message: str, *, deadline: RequestDeadline | None = None
    ) -> str:
        self._observation.provider_calls += 1
        try:
            return await self._provider.generate_response(message, deadline=deadline)
        except OllamaTimeoutError:
            self._observation.provider_error = "http_timeout"
            raise
        except LLMProviderError:
            self._observation.provider_error = "provider_failure"
            raise

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[JsonObject] | None = None,
        *,
        deadline: RequestDeadline | None = None,
    ) -> ChatResponse:
        self._observation.provider_calls += 1
        try:
            reply = await self._provider.chat(messages, tools=tools, deadline=deadline)
        except OllamaTimeoutError:
            self._observation.provider_error = "http_timeout"
            raise
        except LLMProviderError:
            self._observation.provider_error = "provider_failure"
            raise
        self._observation.tool_requests_proposed += len(reply.tool_calls)
        # The orchestrator processes an admitted batch in order and can stop at any prefix.
        self._observation.pending_calls = deque(reply.tool_calls)
        return reply


class EvaluationEvents(logging.Handler):
    """Read approved events only in the active synthetic ASGI request's context."""

    def __init__(self) -> None:
        super().__init__()
        self.active: ContextVar[Observation | None] = ContextVar("eval_observation", default=None)
        self.setFormatter(JsonEventFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        observation = self.active.get()
        event = getattr(record, "event", None)
        if observation is None or event not in {
            "tool_attempt", "inference_attempt", "agent_execution", "support_deadline_exceeded",
            "request_completed", "request_failed",
        }:
            return
        fields = loads(self.format(record))
        if event == "tool_attempt":
            self._record_tool_attempt(observation, fields)
        elif event == "support_deadline_exceeded":
            observation.deadline_exceeded = True
        elif event in {"request_completed", "request_failed"}:
            observation.request_duration_ms = fields["duration_ms"]
        else:
            for key in ("event", "request_id", "timestamp", "level", "logger"):
                del fields[key]
            if event == "inference_attempt":
                observation.inference.append(fields)
            else:
                observation.orchestration = fields

    def _record_tool_attempt(self, observation: Observation, fields: Measurements) -> None:
        arguments = None
        if observation.pending_calls:
            call = observation.pending_calls.popleft()
            if isinstance(call.arguments, dict) and call.arguments.keys() == {"order_id"}:
                order_id = call.arguments["order_id"]
                if type(order_id) is int and 0 < order_id <= 999999:
                    arguments = {"order_id": order_id}
        else:
            observation.unmatched_tool_event = True
        duration = fields["duration_ms"]
        observation.tool_attempts.append(
            ToolAttempt(
                str(fields["tool"]), arguments, str(fields["outcome"]),
                float(duration) if isinstance(duration, (int, float)) else None,
            )
        )
