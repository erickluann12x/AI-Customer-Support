import json
from unittest.mock import Mock

import pytest

from app.tools import registry
from app.tools.order_tool import OrderStatusArguments
from tests.conftest import ApplicationLogs


def test_get_tool_definitions_returns_only_the_order_tool() -> None:
    definition, = registry.get_tool_definitions()

    assert definition == {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Consulta pedidos sintéticos de demonstração pelo identificador.",
            "parameters": OrderStatusArguments.model_json_schema(),
        },
    }


def test_tool_definition_describes_a_required_positive_integer_only() -> None:
    definition, = registry.get_tool_definitions()
    parameters = definition["function"]["parameters"]

    assert parameters["type"] == "object"
    assert parameters["required"] == ["order_id"]
    assert parameters["additionalProperties"] is False
    assert parameters["properties"] == {
        "order_id": {"exclusiveMinimum": 0, "title": "Order Id", "type": "integer"}
    }


def test_tool_definitions_are_independent() -> None:
    expected = registry.get_tool_definitions()
    definitions = registry.get_tool_definitions()
    function = definitions[0]["function"]
    function["parameters"]["properties"]["order_id"]["exclusiveMinimum"] = -1
    function["parameters"]["required"].clear()
    function["name"] = "changed"
    definitions.clear()

    assert registry.get_tool_definitions() == expected


@pytest.mark.parametrize(
    ("order_id", "expected"),
    [
        pytest.param(
            123,
            {
                "order_id": 123,
                "found": True,
                "status": "Em transporte",
                "estimated_delivery": "2026-12-08",
            },
            id="found",
        ),
        pytest.param(999, {"order_id": 999, "found": False}, id="not-found"),
    ],
)
def test_execute_tool_returns_json_serializable_order_result(
    order_id: int,
    expected: dict[str, int | bool | str],
    app_logs: ApplicationLogs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = iter((10.0, 10.125))
    monkeypatch.setattr(registry, "perf_counter", lambda: next(readings))
    result = registry.execute_tool("get_order_status", {"order_id": order_id})

    assert result == expected
    assert json.loads(json.dumps(result)) == expected
    [event] = app_logs.events()
    assert event["event"] == "tool_attempt" and event["request_id"] is None
    assert event["tool"] == "get_order_status" and event["outcome"] == "success"
    assert event["duration_ms"] == 125
    assert {"order_id", "found", "status", "estimated_delivery"}.isdisjoint(event)


def test_tool_definitions_are_json_serializable() -> None:
    definitions = registry.get_tool_definitions()

    assert json.loads(json.dumps(definitions)) == definitions


@pytest.mark.parametrize("name", ["private-unregistered-name", "app.tools.order_tool.get_order_status"])
def test_execute_tool_rejects_unregistered_names(
    name: str, monkeypatch: pytest.MonkeyPatch, app_logs: ApplicationLogs,
) -> None:
    tool = Mock()
    monkeypatch.setattr(registry, "get_order_status", tool)

    with pytest.raises(registry.UnknownToolError):
        registry.execute_tool(name, {"order_id": 123})

    tool.assert_not_called()
    [event] = app_logs.events("tool_attempt")
    assert event["tool"] == "unknown" and event["outcome"] == "unknown_tool"
    assert name not in app_logs.getvalue()


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({}, id="missing-order-id"),
        pytest.param({"order_id": 123, "extra": True}, id="extra-property"),
        pytest.param(None, id="null-arguments"),
        pytest.param('{"order_id": 123}', id="encoded-json"),
        pytest.param([123], id="array"),
        pytest.param(OrderStatusArguments(order_id=123), id="model-instance"),
        pytest.param({"order_id": True}, id="true-order-id"),
        pytest.param({"order_id": False}, id="false-order-id"),
        pytest.param({"order_id": "123"}, id="string-order-id"),
        pytest.param({"order_id": 123.0}, id="float-order-id"),
        pytest.param({"order_id": None}, id="null-order-id"),
        pytest.param({"order_id": 0}, id="zero-order-id"),
        pytest.param({"order_id": -1}, id="negative-order-id"),
    ],
)
def test_execute_tool_rejects_invalid_arguments_before_calling_tool(
    arguments: object, monkeypatch: pytest.MonkeyPatch, app_logs: ApplicationLogs,
) -> None:
    tool = Mock()
    monkeypatch.setattr(registry, "get_order_status", tool)

    with pytest.raises(registry.InvalidToolArgumentsError):
        registry.execute_tool("get_order_status", arguments)

    tool.assert_not_called()
    [event] = app_logs.events("tool_attempt")
    assert event["tool"] == "get_order_status" and event["outcome"] == "invalid_arguments"


def test_execute_tool_propagates_unexpected_errors(
    monkeypatch: pytest.MonkeyPatch, app_logs: ApplicationLogs,
) -> None:
    tool = Mock(side_effect=RuntimeError("unexpected error"))
    monkeypatch.setattr(registry, "get_order_status", tool)

    with pytest.raises(RuntimeError, match="unexpected error"):
        registry.execute_tool("get_order_status", {"order_id": 123})

    tool.assert_called_once_with(123)
    [event] = app_logs.events("tool_attempt")
    assert event["tool"] == "get_order_status" and event["outcome"] == "unexpected_error"
    assert "unexpected error" not in app_logs.getvalue()


def test_execute_tool_rejects_a_valid_id_outside_the_request_context(
    monkeypatch: pytest.MonkeyPatch, app_logs: ApplicationLogs,
) -> None:
    tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", tool)

    with pytest.raises(registry.InvalidToolArgumentsError, match="does not match the request"):
        registry.execute_tool("get_order_status", {"order_id": 456}, expected_order_id=123)

    tool.assert_not_called()
    [event] = app_logs.events("tool_attempt")
    assert event["tool"] == "get_order_status" and event["outcome"] == "contextual_mismatch"
    assert "order_id" not in app_logs.getvalue()
