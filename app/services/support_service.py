from app.providers.llm_provider import LLMProvider
from app.request_deadline import DEFAULT_SUPPORT_REQUEST_DEADLINE_SECONDS, RequestDeadline
from app.services.order_request import recognize_order_request
from app.services.tool_calling_support_adapter import ToolCallingSupportAdapter

_ORDER_LOOKUP_DISABLED = "Nesta demonstração, a consulta de pedidos está desativada."
_UNSUPPORTED_ORDER_ACTION = "Nesta demonstração, só posso consultar pedidos sintéticos."
_MISSING_ORDER_ID = "Informe o número do pedido da demonstração, por exemplo, “pedido 123”."
_AMBIGUOUS_ORDER_ID = (
    "Para consultar, informe um único número de pedido em uma mensagem separada, "
    "por exemplo, “pedido 123”."
)


class SupportService:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        order_lookup: ToolCallingSupportAdapter | None = None,
        deadline_seconds: float = DEFAULT_SUPPORT_REQUEST_DEADLINE_SECONDS,
    ) -> None:
        self._provider = provider
        self._order_lookup = order_lookup
        self.deadline_seconds = deadline_seconds

    async def process_message(self, message: str, *, deadline: RequestDeadline) -> str:
        deadline.check()
        order_request = recognize_order_request(message)
        if order_request is None:
            deadline.check()
            response = await self._provider.generate_response(message, deadline=deadline)
            deadline.check()
            return response
        if order_request == "unsupported":
            return _UNSUPPORTED_ORDER_ACTION
        if self._order_lookup is None:
            return _ORDER_LOOKUP_DISABLED
        if order_request == "missing":
            return _MISSING_ORDER_ID
        if order_request == "ambiguous":
            return _AMBIGUOUS_ORDER_ID
        return await self._order_lookup.lookup_order(message, order_request, deadline=deadline)
