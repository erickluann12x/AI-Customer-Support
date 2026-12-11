from typing import Any

from pydantic import ValidationError

from app.tools.order_tool import OrderStatusArguments, OrderStatusResult, get_order_status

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
    if not isinstance(name, str) or name != _ORDER_STATUS_NAME:
        raise UnknownToolError("Unknown tool.")
    if not isinstance(arguments, dict):
        raise InvalidToolArgumentsError("Tool arguments must be a JSON object.")

    try:
        validated = OrderStatusArguments.model_validate(arguments)
    except ValidationError:
        raise InvalidToolArgumentsError("Tool arguments do not match the schema.") from None

    if expected_order_id is not None and validated.order_id != expected_order_id:
        raise InvalidToolArgumentsError("Tool order ID does not match the request.")
    return get_order_status(validated.order_id)
