import re
from typing import Literal

type OrderRequest = int | Literal["missing", "ambiguous", "unsupported"] | None

_LOOKUP_REQUEST = re.compile(
    r"(?:(?:qual (?:é )?o )?status (?:do meu|do|de) pedido"
    r"|(?:qual (?:é )?a )?previs[aã]o de entrega (?:do meu|do|de) pedido"
    r"|(?:onde est[aá]|cad[eê]) (?:o meu|o|meu) pedido"
    r"|(?:consulte|consultar|rastreie|rastrear) (?:(?:o meu|o|meu) )?pedido"
    r"|pedido)"
    r"(?:(?: +n[úu]mero +| +n[º°o]\.? *| *# *| +)([0-9]{1,6}))?[?.!]?"
)
_ORDER_WORD = re.compile(r"\bpedidos?\b")
_UNSUPPORTED_ACTION = re.compile(r"\b(?:cancel\w*|reembols\w*|estorn\w*|devol\w*)\b")
_LOOKUP_HINT = re.compile(
    r"\b(?:status|situa[çc][aã]o|andamento|previs[aã]o|entrega|rastr\w*"
    r"|consult\w*|verific\w*|onde|cad[eê])\b|\bpedidos? *(?:#|\d|n[º°])|^pedidos?\b"
)


def recognize_order_request(message: str) -> OrderRequest:
    """Recognize a single, complete Portuguese lookup phrase before trusting an order ID."""
    normalized = " ".join(message.casefold().split())
    match = _LOOKUP_REQUEST.fullmatch(normalized)
    if match:
        identifier = match[1]
        if identifier is None:
            return "missing"
        order_id = int(identifier)
        return order_id if order_id > 0 else "ambiguous"

    if _ORDER_WORD.search(normalized):
        if _UNSUPPORTED_ACTION.search(normalized):
            return "unsupported"
        if _LOOKUP_HINT.search(normalized):
            return "ambiguous"
    return None
