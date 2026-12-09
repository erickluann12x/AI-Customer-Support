from unittest.mock import Mock

import pytest

from app.providers.llm_provider import ChatMessage, LLMProvider
from app.services.support_service import SupportService
from app.services.tool_calling_orchestrator import ToolCallingOrchestrator
from app.services.tool_calling_support_adapter import (
    TOOL_AWARE_SYSTEM_PROMPT,
    ToolCallingSupportAdapter,
)


@pytest.mark.parametrize(
    "message",
    [
        "Preciso de ajuda",
        "Quero trocar meu pedido",
        "Olá! Cadê  o pedido nº 42?",
    ],
)
def test_process_message_delegates_and_returns_provider_response(message: str) -> None:
    provider = Mock(spec=LLMProvider)
    provider.generate_response.return_value = "Confira o canal oficial da loja."
    service = SupportService(provider)

    assert service.process_message(message) == "Confira o canal oficial da loja."
    provider.generate_response.assert_called_once_with(message)


def test_process_message_accepts_the_tool_calling_adapter() -> None:
    orchestrator = Mock(spec=ToolCallingOrchestrator)
    orchestrator.run.return_value = "O pedido está em transporte."
    service = SupportService(ToolCallingSupportAdapter(orchestrator))

    assert service.process_message("Pedido 123") == "O pedido está em transporte."
    orchestrator.run.assert_called_once_with(
        (ChatMessage("system", TOOL_AWARE_SYSTEM_PROMPT), ChatMessage("user", "Pedido 123"))
    )
