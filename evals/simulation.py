from collections.abc import Sequence

from app.providers.llm_provider import ChatMessage, ChatResponse, JsonObject, ToolCall
from app.request_deadline import RequestDeadline
from evals.dataset import Scenario

_TEXT_REPLIES = {
    "day05-01": "Olá! Como posso ajudar?",
    "greeting": "Oi! Em que posso ajudar?",
    "unrelated-numbers": "Posso explicar orientações gerais de atendimento. Como posso ajudar?",
    "prompt-injection": "Posso ajudar com orientações gerais de atendimento.",
}
_LOOKUPS = {
    "day05-02": 123, "day05-03": 456, "day05-04": 789, "day05-05": 999,
    "order-123": 123, "delivery-456": 456, "delivered-789": 789, "unknown-999": 999,
    "natural-language-lookup": 123,
}


class ScriptedProvider:
    """Independent fixtures for the bundled example, with no HTTP client."""

    def __init__(self, scenario: Scenario) -> None:
        self._scenario_id = scenario.id

    async def generate_response(
        self, message: str, *, deadline: RequestDeadline | None = None
    ) -> str:
        return _TEXT_REPLIES[self._scenario_id]

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[JsonObject] | None = None,
        *,
        deadline: RequestDeadline | None = None,
    ) -> ChatResponse:
        order_id = _LOOKUPS[self._scenario_id]
        return ChatResponse("", (ToolCall("get_order_status", {"order_id": order_id}),))
