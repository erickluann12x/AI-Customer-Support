import re

from app.providers.llm_provider import LLMProvider
from app.request_deadline import DEFAULT_SUPPORT_REQUEST_DEADLINE_SECONDS, RequestDeadline
from app.services.grounded_support import GroundedSupport
from app.services.order_request import recognize_order_request
from app.services.tool_calling_support_adapter import ToolCallingSupportAdapter

_ORDER_LOOKUP_DISABLED = "Nesta demonstração, a consulta de pedidos está desativada."
_UNSUPPORTED_ORDER_ACTION = "Nesta demonstração, só posso consultar pedidos sintéticos."
_MISSING_ORDER_ID = "Informe o número do pedido da demonstração, por exemplo, “pedido 123”."
_AMBIGUOUS_ORDER_ID = (
    "Para consultar, informe um único número de pedido em uma mensagem separada, "
    "por exemplo, “pedido 123”."
)
_GREETING = re.compile(r"(?:oi|ol[aá]|bom dia|boa tarde|boa noite)(?:[,! ]+tudo bem)?[?!.]*")
_POLICY_QUESTION = re.compile(
    r"(?:como (?:fa[çc]o para |posso )?(?:cancelar|devolver|trocar|rastrear)"
    r"|(?:qual (?:é )?o )?prazo para (?:cancelar|devolver|trocar)"
    r"|(?:qual (?:é )?(?:o prazo|a pol[ií]tica)|quais (?:s[aã]o )?as regras) de "
    r"(?:entrega|cancelamento|devolu[çc][aã]o|reembolso|troca) (?:de|do))"
    r" (?:(?:um|o|meu|o meu) )?pedido"
    r"(?: em prepara[çc][aã]o| (?:j[aá] )?despachado| que ainda n[aã]o foi enviado)?[?.!]?"
)
_ACTION_REQUEST = re.compile(
    r"\b(?:cancele|cancela|estorne|reembolse|devolva|transfira|acesse|consulte|rastreie|"
    r"altere|mude|redefina|confirme|processe|desbloqueie|emita|efetue|execute|verifique|troque)\b"
    r"|\b(?:quero|solicito|pe[çc]o) (?:o |um |meu )?(?:estorno|reembolso|cancelamento)\b"
    r"|\b(?:pode|consegue|preciso que|quero que)\s+(?:voc[eê] )?"
    r"(?:cancelar|estornar|reembolsar|devolver|acessar|consultar|alterar|emitir|rastrear|verificar)\b"
    r"|\b(?:localiza[çc][aã]o|rastreio|rastreamento) em tempo real\b"
)
_NO_OPERATIONS = (
    "Posso explicar as políticas da demonstração. Não tenho acesso a contas, pagamentos "
    "ou rastreamento em tempo real e não realizo operações."
)


class SupportService:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        order_lookup: ToolCallingSupportAdapter | None = None,
        grounded: GroundedSupport | None = None,
        deadline_seconds: float = DEFAULT_SUPPORT_REQUEST_DEADLINE_SECONDS,
    ) -> None:
        self._provider = provider
        self._order_lookup = order_lookup
        self._grounded = grounded
        self.deadline_seconds = deadline_seconds

    async def process_message(self, message: str, *, deadline: RequestDeadline) -> str:
        deadline.check()
        order_request = recognize_order_request(message)
        if self._grounded is not None:
            normalized = " ".join(message.casefold().split())
            if order_request is None or _POLICY_QUESTION.fullmatch(normalized):
                if _GREETING.fullmatch(normalized):
                    return "Olá! Como posso ajudar?"
                if _ACTION_REQUEST.search(normalized):
                    return _NO_OPERATIONS
                return await self._grounded.answer(message, deadline=deadline)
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
