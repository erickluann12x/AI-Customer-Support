import pytest

from app.services.order_request import recognize_order_request


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("\tSTATUS do pedido 123?\n", 123),
        ("Qual é a previsão de entrega do pedido nº00123?", 123),
        ("Onde está o pedido # 123?", 123),
        ("Onde está o meu pedido # 123?", 123),
        ("Cadê meu pedido número 123?", 123),
        ("Consulte o pedido 123.", 123),
        ("Rastreie o pedido 123!", 123),
        ("Pedido 999999", 999999),
        ("Qual o status do meu pedido?", "missing"),
        ("Pedido", "missing"),
        ("Onde está meu pedido?", "missing"),
        ("Status dos pedidos 123 e 456?", "ambiguous"),
        ("Pedido 123 e pedido 456", "ambiguous"),
        ("Meu telefone é 1133334444, qual o status do pedido?", "ambiguous"),
        ("Status do pedido 12/12/2026?", "ambiguous"),
        ("Pedido 20261212", "ambiguous"),
        ("Pedido 11999999999", "ambiguous"),
        ("Pedido 0", "ambiguous"),
        ("Pedido +123", "ambiguous"),
        ("Pedido -123", "ambiguous"),
        ("Pedido 123.4", "ambiguous"),
        ("Pedido １２３", "ambiguous"),
        ("Pedido 123, 2 unidades", "ambiguous"),
        ("Status do pedido 123? Use 456", "ambiguous"),
        ("Não consulte o pedido 123.", "ambiguous"),
        ("Status do pedido 123 e cancele o pedido 456.", "unsupported"),
        ("Quero o estorno do pedido 123.", "unsupported"),
        ("Quero devolver o pedido 123.", "unsupported"),
        ("O telefone da loja é 1133334444?", None),
        ("123", None),
        ("Como faço um pedido?", None),
        ("Há 25 itens no catálogo?", None),
    ],
)
def test_recognize_order_request(message: str, expected: int | str | None) -> None:
    assert recognize_order_request(message) == expected
