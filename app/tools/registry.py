import logging
from time import perf_counter
from typing import Any

from pydantic import ValidationError

from app.observability import log_event
from app.tools.order_tool import OrderStatusArguments, OrderStatusResult, get_order_status

logger = logging.getLogger(__name__)

_ORDER_STATUS_NAME = "get_order_status"


class ToolError(ValueError):
    """An expected rejection of a tool request."""


class UnknownToolError(ToolError):
    """The requested tool is outside the allowlist."""


class InvalidToolArgumentsError(ToolError):
    """The arguments do not satisfy the tool's contract."""


def get_tool_definitions() -> list[dict[str, Any]]:
    """Build fresh tool metadata in Ollama's chat format."""
    return [
        {
            "type": "function",
            "function": {
                "name": _ORDER_STATUS_NAME,
                "description": "Consulta pedidos sintéticos de demonstração pelo identificador.",
                "parameters": OrderStatusArguments.model_json_schema(),
            },
        }
    ]


def execute_tool(
    name: str, arguments: object, *, expected_order_id: int | None = None
) -> OrderStatusResult:
    """Validate arguments and any supplied request context before dispatch."""
    started = perf_counter()
    tool = "unknown"
    outcome = "unexpected_error"
    try:
        if not isinstance(name, str) or name != _ORDER_STATUS_NAME:
            outcome = "unknown_tool"
            raise UnknownToolError("Unknown tool.")
        tool = _ORDER_STATUS_NAME
        if not isinstance(arguments, dict):
            outcome = "invalid_arguments"
            raise InvalidToolArgumentsError("Tool arguments must be a JSON object.")

        try:
            validated = OrderStatusArguments.model_validate(arguments)
        except ValidationError:
            outcome = "invalid_arguments"
            raise InvalidToolArgumentsError("Tool arguments do not match the schema.") from None

        if expected_order_id is not None and validated.order_id != expected_order_id:
            outcome = "contextual_mismatch"
            raise InvalidToolArgumentsError("Tool order ID does not match the request.")
        result = get_order_status(validated.order_id)
        outcome = "success"
        return result
    finally:
        log_event(
            logger,
            "tool_attempt",
            tool=tool,
            outcome=outcome,
            duration_ms=round((perf_counter() - started) * 1000, 3),
        )
