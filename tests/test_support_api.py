import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.parametrize(
    "message",
    [
        pytest.param("Onde está meu pedido?", id="valid"),
        pytest.param(" \tOnde está meu pedido?\n ", id="trimmed"),
    ],
)
def test_send_message_returns_confirmation(message: str) -> None:
    with TestClient(app) as client:
        response = client.post("/support/message", json={"message": message})

    assert response.status_code == 200
    assert response.json() == {"response": "Recebemos sua mensagem: Onde está meu pedido?"}


def test_send_message_accepts_maximum_length_after_trimming() -> None:
    message = "x" * 2000
    with TestClient(app) as client:
        response = client.post("/support/message", json={"message": f" \t{message}\n "})

    assert response.status_code == 200
    assert response.json() == {"response": f"Recebemos sua mensagem: {message}"}


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"message": ""}, id="empty"),
        pytest.param({"message": " \t\n "}, id="whitespace-only"),
        pytest.param({}, id="missing"),
        pytest.param({"message": None}, id="null"),
        pytest.param({"message": 123}, id="non-string"),
        pytest.param({"message": " " + "x" * 2001 + " "}, id="too-long-after-trim"),
    ],
)
def test_send_message_rejects_invalid_request(payload: dict[str, object]) -> None:
    with TestClient(app) as client:
        response = client.post("/support/message", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "message"]


def test_support_request_contract_in_openapi() -> None:
    with TestClient(app) as client:
        openapi = client.get("/openapi.json").json()

    request_body = openapi["paths"]["/support/message"]["post"]["requestBody"]
    schema_ref = request_body["content"]["application/json"]["schema"]["$ref"]
    schema_name = schema_ref.rsplit("/", 1)[-1]
    message = openapi["components"]["schemas"][schema_name]["properties"]["message"]

    assert message["minLength"] == 1
    assert message["maxLength"] == 2000
    description = message["description"]
    assert "whitespace is removed before length validation" in description
    assert "normalized message must contain 1 to 2000 characters" in description
    assert "2000 letters surrounded by spaces are accepted" in description
