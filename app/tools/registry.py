from typing import Any

from pydantic import ValidationError

from app.tools.order_tool import OrderStatusArguments, get_order_status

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


def execute_tool(name: str, arguments: object) -> dict[str, int | bool | str | None]:
    """Dispatch an allowed tool after validating its argument object."""
    if not isinstance(name, str) or name != _ORDER_STATUS_NAME:
        raise UnknownToolError("Unknown tool.")
    if not isinstance(arguments, dict):
        raise InvalidToolArgumentsError("Tool arguments must be a JSON object.")

    try:
        validated = OrderStatusArguments.model_validate(arguments)
    except ValidationError:
        raise InvalidToolArgumentsError("Tool arguments do not match the schema.") from None

    return get_order_status(validated.order_id)
