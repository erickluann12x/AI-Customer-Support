import asyncio
import json
import logging
from datetime import UTC, datetime
from uuid import UUID

import httpx
import pytest
from starlette.responses import JSONResponse
from starlette.types import Message, Receive, Scope, Send

from app import request_logging
from app.config import Settings
from app.dependencies import get_support_service
from app.main import SupportApplication, app
from app.observability import (
    JsonEventFormatter,
    configure_application_logging,
    log_event,
    request_id_context,
)
from app.providers.ollama_provider import OllamaProvider
from app.services.support_service import SupportService
from tests.conftest import ApplicationLogs

pytestmark = pytest.mark.anyio

_PRIVATE_VALUES = (
    "private-customer-message",
    "private-authorization",
    "private-cookie",
    "private-client-id",
    "private-query",
    "private-model-reply",
    "private-hidden-thinking",
    "private-exception-details",
)
_BASE_FIELDS = {"timestamp", "level", "logger", "event", "request_id"}


def test_json_events_are_single_line_and_handlers_are_idempotent(
    app_logs: ApplicationLogs,
) -> None:
    logger = logging.getLogger("app")
    handlers = logger.handlers.copy()
    root_handlers = logging.getLogger().handlers.copy()
    uvicorn_handlers = logging.getLogger("uvicorn").handlers.copy()

    configure_application_logging()
    configure_application_logging()
    log_event(
        logging.getLogger("app.example"),
        "request_completed",
        method="GET",
        route="/test\nliteral",
        status_code=200,
        duration_ms=float("inf"),
        private_field="extra-private-details",
    )

    assert sum(isinstance(handler.formatter, JsonEventFormatter) for handler in handlers) == 1
    assert logger.handlers == handlers
    assert not logger.propagate
    assert logging.getLogger().handlers == root_handlers
    assert logging.getLogger("uvicorn").handlers == uvicorn_handlers
    [line] = app_logs.getvalue().splitlines()
    event = json.loads(line)
    assert set(event) == _BASE_FIELDS | {"method", "route", "status_code", "duration_ms"}
    assert event["timestamp"].endswith("Z")
    assert datetime.fromisoformat(event["timestamp"]).tzinfo is UTC
    assert event["level"] == "INFO" and event["logger"] == "app.example"
    assert event["event"] == "request_completed" and event["request_id"] is None
    assert event["route"] == "/test\nliteral" and event["duration_ms"] is None
    assert "extra-private-details" not in line


@pytest.mark.parametrize(
    ("status", "terminal", "inference_outcome", "request_outcome"),
    [
        (200, "request_completed", "success", None),
        (422, "request_completed", None, None),
        (503, "request_failed", "http_timeout", "http_5xx"),
        (500, "request_failed", "unexpected_error", "unexpected_error"),
    ],
)
async def test_support_http_statuses_and_inference_share_a_server_request_id(
    status: int,
    terminal: str,
    inference_outcome: str | None,
    request_outcome: str | None,
    app_logs: ApplicationLogs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_ids: list[str | None] = []

    def infer(request: httpx.Request) -> httpx.Response:
        observed_ids.append(request_id_context.get())
        if status == 503:
            raise httpx.ReadTimeout("private-exception-details", request=request)
        if status == 500:
            raise RuntimeError("private-exception-details")
        return httpx.Response(
            200,
            json={
                "message": {"content": "private-model-reply", "thinking": "private-hidden-thinking"}
            },
        )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(infer)) as ollama_client,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client,
    ):
        service = SupportService(OllamaProvider(Settings(), ollama_client))
        monkeypatch.setitem(app.dependency_overrides, get_support_service, lambda: service)
        payload: dict[str, object] = {"message": "private-customer-message"}
        if status == 422:
            payload = {"message": {"invalid": "private-customer-message"}}
        response = await client.post(
            "/support/message?secret=private-query",
            headers={
                "X-Request-ID": "private-client-id",
                "Authorization": "Bearer private-authorization",
                "Cookie": "session=private-cookie",
            },
            json=payload,
        )

    assert response.status_code == status
    if status == 200:
        assert response.json() == {"response": "private-model-reply"}
    elif status == 422:
        assert response.json()["detail"][0]["loc"] == ["body", "message"]
    elif status == 503:
        assert response.json() == {
            "detail": "O atendimento está temporariamente indisponível. Tente novamente mais tarde."
        }
    else:
        assert response.text == "Internal Server Error"
    [request_id] = response.headers.get_list("X-Request-ID")
    assert UUID(request_id).version == 4
    assert request_id_context.get() is None
    expected_events = ["request_started"]
    if inference_outcome is not None:
        expected_events.append("inference_attempt")
    expected_events.append(terminal)
    results = app_logs.events()
    assert [event["event"] for event in results] == expected_events
    assert {event["request_id"] for event in results} == {request_id}
    assert results[0]["method"] == results[-1]["method"] == "POST"
    assert results[-1]["route"] == "/support/message"
    assert results[-1]["status_code"] == status
    assert results[-1].get("outcome") == request_outcome
    if inference_outcome is not None:
        assert observed_ids == [request_id]
        assert set(results[1]) == _BASE_FIELDS | {
            "provider", "model", "state", "outcome", "duration_ms", "http_duration_ms", "remaining_ms"
        }
        assert results[1]["provider"] == "ollama"
        assert results[1]["model"] == "qwen3:4b"
        assert results[1]["outcome"] == inference_outcome
        assert results[1]["remaining_ms"] >= 0
    else:
        assert observed_ids == []
    assert all(value not in app_logs.getvalue() for value in _PRIVATE_VALUES)


async def test_concurrent_requests_isolate_context_before_and_after_provider_io(
    app_logs: ApplicationLogs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = asyncio.Barrier(2)
    observed: dict[str, tuple[str | None, str | None]] = {}

    async def infer(request: httpx.Request) -> httpx.Response:
        message = json.loads(request.content)["messages"][-1]["content"]
        before = request_id_context.get()
        await barrier.wait()
        observed[message] = (before, request_id_context.get())
        return httpx.Response(200, json={"message": {"content": message}})

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(infer)) as ollama_client,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver",
        ) as client,
    ):
        service = SupportService(OllamaProvider(Settings(), ollama_client))
        monkeypatch.setitem(app.dependency_overrides, get_support_service, lambda: service)

        async def send_request(message: str) -> httpx.Response:
            assert request_id_context.get() == "parent-context"
            response = await client.post("/support/message", json={"message": message})
            assert request_id_context.get() == "parent-context"
            return response

        token = request_id_context.set("parent-context")
        try:
            async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
                first = tasks.create_task(send_request("first synthetic request"))
                second = tasks.create_task(send_request("second synthetic request"))
            assert request_id_context.get() == "parent-context"
        finally:
            request_id_context.reset(token)

    events = app_logs.events()
    ids = set()
    for message, task in (("first synthetic request", first), ("second synthetic request", second)):
        response = task.result()
        assert response.status_code == 200
        assert response.json() == {"response": message}
        request_id = response.headers["X-Request-ID"]
        ids.add(request_id)
        assert observed[message] == (request_id, request_id)
        assert [event["event"] for event in events if event["request_id"] == request_id] == [
            "request_started", "inference_attempt", "request_completed"
        ]
    assert len(ids) == 2
    assert {event["request_id"] for event in events} == ids
    assert "parent-context" not in app_logs.getvalue()


@pytest.mark.parametrize("outcome", ["unexpected_error", "cancelled"])
async def test_context_is_restored_after_exception_propagates_in_same_task(
    outcome: str, app_logs: ApplicationLogs,
) -> None:
    api = SupportApplication()
    failure = (
        RuntimeError("private-runtime")
        if outcome == "unexpected_error"
        else asyncio.CancelledError()
    )

    @api.get("/fail")
    async def fail() -> None:
        assert request_id_context.get() not in (None, "prior-context")
        raise failure

    token = request_id_context.set("prior-context")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://testserver",
        ) as client:
            with pytest.raises(type(failure)) as caught:
                await client.get("/fail")
        assert caught.value is failure
        assert request_id_context.get() == "prior-context"
    finally:
        request_id_context.reset(token)

    started, failed = app_logs.events()
    assert started["request_id"] == failed["request_id"]
    assert failed["outcome"] == outcome
    assert failed["status_code"] == (500 if outcome == "unexpected_error" else None)
    assert "private-runtime" not in app_logs.getvalue()


async def test_duration_covers_asgi_send_and_application_cleanup(
    app_logs: ApplicationLogs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = iter((5, 5.125))
    timing_points: list[str] = []

    async def inner_app(scope: Scope, receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"private-body"})
        timing_points.append("finished cleanup")

    async def receive() -> Message:
        raise AssertionError("No request body is expected")

    async def send(message: Message) -> None:
        assert not app_logs.events("request_completed")
        await asyncio.sleep(0)
        timing_points.append(message["type"])

    def clock() -> float:
        reading = next(readings)
        if reading == 5.125:
            assert timing_points == ["http.response.start", "http.response.body", "finished cleanup"]
        return reading

    monkeypatch.setattr(request_logging, "perf_counter", clock)
    await request_logging.RequestLoggingMiddleware(inner_app)(
        {"type": "http", "method": "GET"}, receive, send
    )

    [completed] = app_logs.events("request_completed")
    assert completed["duration_ms"] == 125
    assert request_id_context.get() is None
    assert "private-body" not in app_logs.getvalue()


async def test_route_templates_and_fallback_do_not_log_raw_path_or_custom_method(
    app_logs: ApplicationLogs,
) -> None:
    api = SupportApplication()

    @api.get("/orders/{order_id}")
    async def read_order(order_id: str) -> JSONResponse:
        return JSONResponse({"order_id": order_id}, headers={"X-Request-ID": "private-response-id"})

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://testserver",
    ) as client:
        matched = await client.get("/orders/private-order-id")
        unmatched = await client.request("PRIVATE-METHOD", "/private-path")

    assert matched.json() == {"order_id": "private-order-id"}
    assert unmatched.status_code == 404
    first, second = app_logs.events("request_completed")
    assert first["route"] == "/orders/{order_id}"
    assert second["route"] == "unresolved" and second["method"] == "OTHER"
    assert matched.headers.get_list("X-Request-ID") == [first["request_id"]]
    assert unmatched.headers.get_list("X-Request-ID") == [second["request_id"]]
    assert first["request_id"] != second["request_id"]
    assert all(
        value not in app_logs.getvalue()
        for value in ("private-order-id", "private-path", "PRIVATE-METHOD", "private-response-id")
    )
