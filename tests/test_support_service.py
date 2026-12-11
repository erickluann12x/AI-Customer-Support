from unittest.mock import Mock

import pytest

from app.providers.llm_provider import ChatMessage, LLMProvider
from app.request_deadline import RequestDeadline
from app.services.support_service import SupportService
from app.services.tool_calling_orchestrator import ToolCallingError, ToolCallingOrchestrator
from app.services.tool_calling_support_adapter import (
    TOOL_AWARE_SYSTEM_PROMPT,
    ToolCallingSupportAdapter,
)
from app.tools.order_tool import OrderStatusResult

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "message",
    [
        "Preciso de ajuda",
        "Quero trocar meu pedido",
        "Olá! A loja 42 tem um canal oficial?",
    ],
)
async def test_process_message_delegates_and_returns_provider_response(
    message: str, active_deadline: RequestDeadline
) -> None:
    provider = Mock(spec=LLMProvider)
    provider.generate_response.return_value = "Confira o canal oficial da loja."
    service = SupportService(provider)

    assert await service.process_message(message, deadline=active_deadline) == (
        "Confira o canal oficial da loja."
    )
    provider.generate_response.assert_awaited_once_with(message, deadline=active_deadline)


async def test_process_message_accepts_the_tool_calling_adapter(
    active_deadline: RequestDeadline,
) -> None:
    provider = Mock(spec=LLMProvider)
    orchestrator = Mock(spec=ToolCallingOrchestrator)
    orchestrator.run.return_value = {
        "order_id": 123,
        "found": True,
        "status": "Em transporte",
        "estimated_delivery": "2026-12-08",
    }
    service = SupportService(provider, order_lookup=ToolCallingSupportAdapter(orchestrator))
    message = "  Status  do pedido nº 00123? "

    assert await service.process_message(message, deadline=active_deadline) == (
        "Na demonstração, o pedido 123 está em transporte. "
        "A entrega está estimada para 08/12/2026, sem garantia."
    )
    orchestrator.run.assert_awaited_once_with(
        (ChatMessage("system", TOOL_AWARE_SYSTEM_PROMPT), ChatMessage("user", message)),
        expected_order_id=123,
        deadline=active_deadline,
    )
    provider.generate_response.assert_not_called()


@pytest.mark.parametrize(
    "result",
    [
        pytest.param({"order_id": 456, "found": False}, id="wrong-result-id"),
        pytest.param(
            {"order_id": 123, "found": True, "status": "Entregue"}, id="missing-estimate-field"
        ),
        pytest.param(
            {"order_id": 123, "found": True, "status": "Entregue", "estimated_delivery": "amanhã"},
            id="invalid-estimate",
        ),
    ],
)
async def test_adapter_rejects_invalid_lookup_results(
    result: OrderStatusResult, active_deadline: RequestDeadline
) -> None:
    orchestrator = Mock(spec=ToolCallingOrchestrator)
    orchestrator.run.return_value = result

    with pytest.raises(ToolCallingError):
        await ToolCallingSupportAdapter(orchestrator).lookup_order(
            "Pedido 123", 123, deadline=active_deadline
        )
