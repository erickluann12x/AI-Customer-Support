import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app import config, dependencies
from app.main import app
from app.providers.llm_provider import ChatResponse, ToolCall
from app.providers import ollama_provider
from app.providers.ollama_provider import OllamaProvider
from app.request_deadline import RequestDeadline, SupportDeadlineExceededError, support_deadline
from app.routers import support
from app.services.tool_calling_orchestrator import ToolCallingOrchestrator
from app.tools import registry
from app.tools.order_tool import OrderStatusResult

pytestmark = pytest.mark.anyio

SUPPORT_URL = "/support/message"
UNAVAILABLE = {
    "detail": "O atendimento está temporariamente indisponível. Tente novamente mais tarde."
}
SENSITIVE = "synthetic-private-value"


@dataclass
class ManualClock:
    now: float

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
async def clock(monkeypatch: pytest.MonkeyPatch) -> ManualClock:
    loop = asyncio.get_running_loop()
    clock = ManualClock(loop.time())
    monkeypatch.setattr(loop, "time", clock)
    return clock


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, str]:
    monkeypatch.chdir(tmp_path)
    values = {"SUPPORT_REQUEST_DEADLINE_SECONDS": "10", "OLLAMA_TIMEOUT_SECONDS": "25"}
    monkeypatch.setattr(config, "environ", values)
    return values


class PendingBody(httpx.AsyncByteStream):
    def __init__(self, wait_for_cancellation: Callable[[], Awaitable[None]]) -> None:
        self._wait_for_cancellation = wait_for_cancellation
        self.cancelled = False
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"message":'
        try:
            await self._wait_for_cancellation()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise AssertionError("Expected HTTP body reading to be cancelled")

    async def aclose(self) -> None:
        await asyncio.sleep(0)
        self.closed = True


def api_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


def offer_lookup(order_id: int) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_order_status", "arguments": {"order_id": order_id}}}
                ],
            }
        },
    )


@pytest.mark.parametrize("tool_enabled", [False, True])
async def test_deadline_cancels_http_body_read_and_closes_owned_resources(
    tool_enabled: bool,
    clock: ManualClock,
    settings: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings["SUPPORT_TOOL_CALLING_ENABLED"] = str(tool_enabled)
    caplog.set_level(logging.INFO, logger="app.providers.ollama_provider")
    caplog.set_level(logging.INFO, logger="app.routers.support")
    loop = asyncio.get_running_loop()

    async def advance_past_deadline() -> None:
        pending = loop.create_future()

        def fail_if_not_cancelled() -> None:
            if not pending.done():
                pending.set_exception(AssertionError("The deadline did not cancel the HTTP read"))

        watchdog = loop.call_at(clock() + 11, fail_if_not_cancelled)
        clock.advance(12)
        try:
            await pending
        finally:
            watchdog.cancel()

    body = PendingBody(advance_past_deadline)
    handler = Mock(return_value=httpx.Response(200, stream=body))
    transport = httpx.MockTransport(handler)
    close_transport = AsyncMock(wraps=transport.aclose)
    monkeypatch.setattr(transport, "aclose", close_transport)
    owned_client = httpx.AsyncClient(transport=transport)
    create_client = Mock(return_value=owned_client)
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    async with api_client() as client:
        monkeypatch.setattr(httpx, "AsyncClient", create_client)
        message = "Pedido 123" if tool_enabled else SENSITIVE
        response = await client.post(SUPPORT_URL, json={"message": message})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE
    assert body.cancelled and body.closed and owned_client.is_closed
    close_transport.assert_awaited_once()
    create_client.assert_called_once_with(trust_env=False)
    handler.assert_called_once()
    assert handler.call_args.args[0].extensions["timeout"]["read"] == 25
    order_tool.assert_not_called()
    assert "inference_attempt provider=ollama state=cancelled outcome=cancelled" in caplog.text
    assert "remaining_ms=0.000" in caplog.text
    assert "support_deadline_exceeded" in caplog.messages
    assert SENSITIVE not in caplog.text


async def test_external_cancellation_propagates_and_borrowed_client_stays_open(
    settings: dict[str, str], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings["SUPPORT_TOOL_CALLING_ENABLED"] = "true"
    caplog.set_level(logging.INFO, logger="app.providers.ollama_provider")
    caplog.set_level(logging.INFO, logger="app.routers.support")

    async def cancel_from_event_loop() -> None:
        task = asyncio.current_task()
        assert task is not None
        asyncio.get_running_loop().call_soon(task.cancel, SENSITIVE)
        await asyncio.Future()

    body = PendingBody(cancel_from_event_loop)
    handler = Mock(side_effect=[
        httpx.Response(200, stream=body),
        httpx.Response(200, json={"message": {"content": "Como posso ajudar?"}}),
    ])
    order_tool = Mock()
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ollama_client,
        api_client() as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        task = asyncio.create_task(client.post(SUPPORT_URL, json={"message": "Pedido 123"}))
        with pytest.raises(asyncio.CancelledError, match=SENSITIVE):
            await task
        assert body.cancelled and body.closed
        assert not ollama_client.is_closed

        response = await client.post(SUPPORT_URL, json={"message": "Olá"})

    assert response.status_code == 200
    assert response.json() == {"response": "Como posso ajudar?"}
    assert handler.call_count == 2
    order_tool.assert_not_called()
    assert "inference_attempt provider=ollama state=cancelled outcome=cancelled" in caplog.text
    assert "support_deadline_exceeded" not in caplog.messages
    assert SENSITIVE not in caplog.text


async def test_concurrent_support_requests_have_independent_deadlines(
    clock: ManualClock, settings: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first_reading = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def wait_in_first_request() -> None:
        pending = loop.create_future()

        def fail_if_not_cancelled() -> None:
            if not pending.done():
                pending.set_exception(AssertionError("The first request did not expire"))

        watchdog = loop.call_at(clock() + 10.5, fail_if_not_cancelled)
        first_reading.set()
        try:
            await pending
        finally:
            watchdog.cancel()

    first_body = PendingBody(wait_in_first_request)

    def handle(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["messages"][-1]["content"] == "Primeira pergunta":
            return httpx.Response(200, stream=first_body)
        clock.advance(8)
        return httpx.Response(200, json={"message": {"content": "Segunda resposta"}})

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handle)) as ollama_client,
        api_client() as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        first = asyncio.create_task(client.post(SUPPORT_URL, json={"message": "Primeira pergunta"}))
        await first_reading.wait()
        clock.advance(3)
        second = await client.post(SUPPORT_URL, json={"message": "Segunda pergunta"})
        expired = await first

    assert expired.status_code == 503
    assert expired.json() == UNAVAILABLE
    assert first_body.cancelled and first_body.closed
    assert second.status_code == 200
    assert second.json() == {"response": "Segunda resposta"}


async def test_inference_rounds_share_one_budget_and_preserve_order_validation(
    clock: ManualClock,
    settings: dict[str, str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings["SUPPORT_TOOL_CALLING_ENABLED"] = "true"
    caplog.set_level(logging.INFO, logger="app.providers.ollama_provider")
    monkeypatch.setattr(ollama_provider, "perf_counter", clock)
    payloads: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        if len(payloads) == 1:
            clock.advance(3)
            return offer_lookup(456)
        clock.advance(4)
        return offer_lookup(123)

    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handle)) as ollama_client,
        api_client() as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        response = await client.post(SUPPORT_URL, json={"message": "Pedido 123"})

    assert response.status_code == 200
    assert response.json() == {
        "response": "Na demonstração, o pedido 123 está em transporte. "
        "A entrega está estimada para 08/12/2026, sem garantia."
    }
    order_tool.assert_called_once_with(123)
    assert len(payloads) == 2 and all("tools" in payload for payload in payloads)
    assert caplog.messages == [
        "inference_attempt provider=ollama state=completed outcome=success "
        "duration_ms=3000.000 remaining_ms=7000.000",
        "inference_attempt provider=ollama state=completed outcome=success "
        "duration_ms=4000.000 remaining_ms=3000.000",
    ]


async def test_no_retry_when_rejected_tool_check_uses_the_remaining_budget(
    clock: ManualClock, settings: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings["SUPPORT_TOOL_CALLING_ENABLED"] = "true"
    execute_tool = registry.execute_tool
    order_tool = Mock(wraps=registry.get_order_status)
    monkeypatch.setattr(registry, "get_order_status", order_tool)

    def reject_after_consuming_budget(
        name: str, arguments: object, *, expected_order_id: int | None = None
    ) -> OrderStatusResult:
        clock.advance(6)
        return execute_tool(name, arguments, expected_order_id=expected_order_id)

    monkeypatch.setattr(registry, "execute_tool", reject_after_consuming_budget)

    def handle(request: httpx.Request) -> httpx.Response:
        clock.advance(5)
        return offer_lookup(456)

    handler = Mock(side_effect=handle)
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ollama_client,
        api_client() as client,
    ):
        monkeypatch.setattr(
            dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama_client)
        )
        response = await client.post(SUPPORT_URL, json={"message": "Pedido 123"})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE
    handler.assert_called_once()
    order_tool.assert_not_called()


async def test_orchestrator_checks_budget_before_inference_and_before_tool(
    clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def late_inference(*args: object, **kwargs: object) -> ChatResponse:
        clock.advance(2)
        return ChatResponse("", (ToolCall("get_order_status", {"order_id": 123}),))

    provider = Mock(spec=OllamaProvider)
    provider.chat.side_effect = late_inference
    execute_tool = Mock()
    monkeypatch.setattr(registry, "execute_tool", execute_tool)
    orchestrator = ToolCallingOrchestrator(provider)

    with pytest.raises(SupportDeadlineExceededError):
        await orchestrator.run([], expected_order_id=123, deadline=RequestDeadline(clock(), clock))
    provider.chat.assert_not_awaited()

    with pytest.raises(SupportDeadlineExceededError):
        await orchestrator.run(
            [], expected_order_id=123, deadline=RequestDeadline(clock() + 1, clock)
        )
    provider.chat.assert_awaited_once()
    execute_tool.assert_not_called()


async def test_late_tool_result_is_discarded(
    clock: ManualClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_order_status = registry.get_order_status

    def late_lookup(order_id: int) -> OrderStatusResult:
        clock.advance(2)
        return get_order_status(order_id)

    lookup = Mock(side_effect=late_lookup)
    monkeypatch.setattr(registry, "get_order_status", lookup)
    provider = Mock(spec=OllamaProvider)
    provider.chat.return_value = ChatResponse("", (ToolCall("get_order_status", {"order_id": 123}),))

    with pytest.raises(SupportDeadlineExceededError):
        await ToolCallingOrchestrator(provider).run(
            [], expected_order_id=123, deadline=RequestDeadline(clock() + 1, clock)
        )

    lookup.assert_called_once_with(123)
    provider.chat.assert_awaited_once()


async def test_deadline_covers_final_http_response_construction(
    clock: ManualClock, settings: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = Mock(spec=OllamaProvider)
    provider.generate_response.return_value = "Como posso ajudar?"
    monkeypatch.setattr(dependencies, "OllamaProvider", Mock(return_value=provider))
    response_model = support.SupportResponse

    def construct_response(*, response: str) -> support.SupportResponse:
        clock.advance(10)
        return response_model(response=response)

    monkeypatch.setattr(support, "SupportResponse", construct_response)

    async with api_client() as client:
        response = await client.post(SUPPORT_URL, json={"message": "Olá"})

    assert response.status_code == 503
    assert response.json() == UNAVAILABLE
    provider.generate_response.assert_awaited_once()


async def test_unrelated_timeout_error_propagates() -> None:
    with pytest.raises(TimeoutError, match="unexpected timeout"):
        async with support_deadline(10):
            raise TimeoutError("unexpected timeout")
