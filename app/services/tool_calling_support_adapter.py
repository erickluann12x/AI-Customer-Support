from datetime import date

from app.providers.llm_provider import ChatMessage
from app.request_deadline import RequestDeadline
from app.services.tool_calling_orchestrator import ToolCallingError, ToolCallingOrchestrator
from app.tools.order_tool import OrderStatusResult


TOOL_AWARE_SYSTEM_PROMPT = (
    "Você está em uma demonstração com pedidos sintéticos. Solicite a consulta com "
    "get_order_status e use como order_id apenas o número de pedido explicitamente informado "
    "pelo usuário, convertido para inteiro positivo. Se uma chamada for rejeitada, corrija a "
    "chamada usando o mesmo número de pedido. A aplicação apresenta o resultado ao usuário."
)


class ToolCallingSupportAdapter:
    def __init__(self, orchestrator: ToolCallingOrchestrator) -> None:
        self._orchestrator = orchestrator

    async def lookup_order(self, message: str, order_id: int, *, deadline: RequestDeadline) -> str:
        messages = (ChatMessage("system", TOOL_AWARE_SYSTEM_PROMPT), ChatMessage("user", message))
        result = await self._orchestrator.run(
            messages, expected_order_id=order_id, deadline=deadline
        )
        deadline.check()
        response = _format_order_result(order_id, result)
        deadline.check()
        return response


def _format_order_result(order_id: int, result: OrderStatusResult) -> str:
    result_id = result.get("order_id")
    if type(result_id) is not int or result_id != order_id:
        raise ToolCallingError("Order lookup returned an unexpected identifier.")

    if result.get("found") is False:
        return f"O pedido {order_id} não foi encontrado nos dados da demonstração."

    status = result.get("status")
    if (
        result.get("found") is not True
        or not isinstance(status, str)
        or not status.strip()
        or "estimated_delivery" not in result
    ):
        raise ToolCallingError("Order lookup returned an invalid result.")

    response = f"Na demonstração, o pedido {order_id} está {status.strip().lower()}."
    estimate = result["estimated_delivery"]
    if estimate is None:
        return f"{response} Não há previsão de entrega disponível."
    if not isinstance(estimate, str):
        raise ToolCallingError("Order lookup returned an invalid delivery estimate.")
    try:
        delivery_date = date.fromisoformat(estimate)
    except ValueError:
        raise ToolCallingError("Order lookup returned an invalid delivery estimate.") from None
    return f"{response} A entrega está estimada para {delivery_date:%d/%m/%Y}, sem garantia."
