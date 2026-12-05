import json

import pytest
from pydantic import ValidationError

from app.tools.order_tool import get_order_status


@pytest.mark.parametrize(
    ("order_id", "status", "estimated_delivery"),
    [
        (123, "Em transporte", "2026-12-08"),
        (456, "Em preparação", "2026-12-10"),
        (789, "Entregue", None),
    ],
)
def test_get_order_status_returns_synthetic_order(
    order_id: int, status: str, estimated_delivery: str | None
) -> None:
    assert get_order_status(order_id) == {
        "order_id": order_id,
        "found": True,
        "status": status,
        "estimated_delivery": estimated_delivery,
    }


def test_get_order_status_reports_unknown_order() -> None:
    assert get_order_status(999) == {"order_id": 999, "found": False}


@pytest.mark.parametrize(
    ("order_id", "error_type"),
    [
        pytest.param(True, "int_type", id="true"),
        pytest.param(False, "int_type", id="false"),
        pytest.param("123", "int_type", id="string"),
        pytest.param(123.0, "int_type", id="float"),
        pytest.param(None, "int_type", id="null"),
        pytest.param(0, "greater_than", id="zero"),
        pytest.param(-1, "greater_than", id="negative"),
    ],
)
def test_get_order_status_rejects_invalid_order_id(order_id: object, error_type: str) -> None:
    with pytest.raises(ValidationError) as error:
        get_order_status(order_id)  # type: ignore[arg-type]

    validation_error, = error.value.errors()
    assert validation_error["type"] == error_type


@pytest.mark.parametrize("order_id", [123, 789, 999])
def test_get_order_status_result_is_json_serializable(order_id: int) -> None:
    result = get_order_status(order_id)

    assert json.loads(json.dumps(result)) == result


def test_get_order_status_result_mutation_does_not_change_stored_order() -> None:
    result = get_order_status(123)
    result["status"] = "Alterado"
    result["estimated_delivery"] = None

    assert get_order_status(123) == {
        "order_id": 123,
        "found": True,
        "status": "Em transporte",
        "estimated_delivery": "2026-12-08",
    }


@pytest.mark.parametrize("order_id", [123, 999])
def test_get_order_status_is_deterministic(order_id: int) -> None:
    first_result = get_order_status(order_id)

    assert get_order_status(order_id) == first_result
