import pytest

from app.services.support_service import SupportService


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Preciso de ajuda", "Recebemos sua mensagem: Preciso de ajuda"),
        ("Quero trocar meu pedido", "Recebemos sua mensagem: Quero trocar meu pedido"),
        ("Olá! Cadê  o pedido nº 42?", "Recebemos sua mensagem: Olá! Cadê  o pedido nº 42?"),
    ],
)
def test_process_message(message: str, expected: str) -> None:
    service = SupportService()

    assert service.process_message(message) == expected
