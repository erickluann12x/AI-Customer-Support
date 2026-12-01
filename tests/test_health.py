from fastapi.testclient import TestClient

from app.main import app


def test_health_check() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_response_contract_in_openapi() -> None:
    with TestClient(app) as client:
        openapi = client.get("/openapi.json").json()

    responses = openapi["paths"]["/health"]["get"]["responses"]
    schema_ref = responses["200"]["content"]["application/json"]["schema"]["$ref"]
    schema_name = schema_ref.rsplit("/", 1)[-1]
    schema = openapi["components"]["schemas"][schema_name]

    assert "status" in schema["required"]
    assert schema["properties"]["status"]["const"] == "ok"
