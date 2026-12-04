from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import dependencies
from app.main import app


def test_health_check_without_provider_or_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    load_settings = Mock(side_effect=AssertionError("health must not load provider settings"))
    provider = Mock(side_effect=AssertionError("health must not instantiate a provider"))
    monkeypatch.setattr(dependencies, "load_settings", load_settings)
    monkeypatch.setattr(dependencies, "OllamaProvider", provider)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    load_settings.assert_not_called()
    provider.assert_not_called()


def test_health_response_contract_in_openapi() -> None:
    with TestClient(app) as client:
        openapi = client.get("/openapi.json").json()

    responses = openapi["paths"]["/health"]["get"]["responses"]
    schema_ref = responses["200"]["content"]["application/json"]["schema"]["$ref"]
    schema_name = schema_ref.rsplit("/", 1)[-1]
    schema = openapi["components"]["schemas"][schema_name]

    assert "status" in schema["required"]
    assert schema["properties"]["status"]["const"] == "ok"
