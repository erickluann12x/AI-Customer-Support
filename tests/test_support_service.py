from unittest.mock import Mock

import pytest

from app.providers.llm_provider import LLMProvider
from app.services.support_service import SupportService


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
