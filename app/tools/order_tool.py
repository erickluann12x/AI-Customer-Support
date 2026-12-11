from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

OrderId = Annotated[int, Field(strict=True, gt=0)]
type OrderStatusResult = dict[str, int | bool | str | None]
_ORDER_ID_ADAPTER = TypeAdapter(OrderId)


class OrderStatusArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: OrderId


# Synthetic demonstration data only. No real orders or customer information.
_SYNTHETIC_ORDERS: dict[int, tuple[str, str | None]] = {
    123: ("Em transporte", "2026-12-08"),
    456: ("Em preparação", "2026-12-10"),
    789: ("Entregue", None),
}


def get_order_status(order_id: int) -> OrderStatusResult:
    """Look up an order in the synthetic demonstration data."""
    order_id = _ORDER_ID_ADAPTER.validate_python(order_id)
    order = _SYNTHETIC_ORDERS.get(order_id)
    if order is None:
        return {"order_id": order_id, "found": False}

    status, estimated_delivery = order
    return {
        "order_id": order_id,
        "found": True,
        "status": status,
        "estimated_delivery": estimated_delivery,
    }
