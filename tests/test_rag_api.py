import asyncio
import json
from collections.abc import AsyncIterator
from functools import partial
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from starlette.datastructures import State

from app import dependencies
from app.config import Settings
from app.main import app
from app.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from app.providers.ollama_provider import OllamaProvider
from app.request_deadline import RequestDeadline, SupportDeadlineExceededError
from app.retrieval import pipeline
from app.retrieval.pipeline import RetrievalIndex
from app.services.grounded_support import ABSTENTION, GROUNDED_PROMPT
from tests.conftest import ApplicationLogs

pytestmark = pytest.mark.anyio
URL = "/support/message"
UNAVAILABLE = {"detail": "O atendimento está temporariamente indisponível. Tente novamente mais tarde."}


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = Settings(support_rag_enabled=True, support_tool_calling_enabled=True)
    monkeypatch.setattr(dependencies, "load_settings", lambda: settings)
    monkeypatch.setattr(app, "state", State({"knowledge_index": dependencies.ApplicationIndex()}))
    return settings


def successful_embedding(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    return httpx.Response(200, json={
        "embeddings": [[1, 0] if text.startswith(("## Meios aceitos", "Instruct: ")) else [0, 1] for text in texts],
    })


def chat_reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": content}})


@pytest.fixture
def transport() -> AsyncMock:
    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return successful_embedding(request)
        return chat_reply('{"decision":"answer","response":"Pix e cartão de crédito.","sources":["payments:0002"]}')

    return AsyncMock(side_effect=handle)


@pytest.fixture
async def client(settings: Settings, transport: AsyncMock, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(transport)) as ollama,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as api,
    ):
        monkeypatch.setattr(dependencies, "OllamaProvider", partial(OllamaProvider, client=ollama))
        monkeypatch.setattr(dependencies, "OllamaEmbeddingProvider", partial(OllamaEmbeddingProvider, client=ollama))
        yield api


async def test_rag_disabled_never_constructs_embedding_provider(
    client: httpx.AsyncClient, settings: Settings, transport: AsyncMock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings.support_rag_enabled = False
    constructor = Mock(side_effect=AssertionError("Unexpected embedding provider"))
    monkeypatch.setattr(dependencies, "OllamaEmbeddingProvider", constructor)
    transport.side_effect = [chat_reply("Resposta geral.")]
    response = await client.post(URL, json={"message": "Quais as formas de pagamento?"})
    assert response.json() == {"response": "Resposta geral."}
    assert transport.await_args.args[0].url.path == "/api/chat"
    assert "format" not in json.loads(transport.await_args.args[0].content)
    constructor.assert_not_called()


async def test_real_dependency_reuses_index_and_correlates_safe_events(
    client: httpx.AsyncClient, transport: AsyncMock, app_logs: ApplicationLogs,
) -> None:
    for message in ("Quais as formas de pagamento?", "É possível pagar com Pix?"):
        response = await client.post(URL, json={"message": message})
        assert response.status_code == 200
        assert response.json() == {"response": "Pix e cartão de crédito.\n\nFontes: payments:0002"}
        event = app_logs.events("rag_execution")[-1]
        assert event["request_id"] == response.headers["X-Request-ID"]
        assert event["outcome"] == "answer" and event["retrieved_count"] == 6
        assert 1 <= event["selected_count"] <= 6
        assert "Pix e cartão" not in app_logs.getvalue()
        assert message not in app_logs.getvalue()
    calls = [json.loads(call.args[0].content) for call in transport.await_args_list]
    assert [len(call["input"]) for call in calls if "input" in call] == [8, 8, 8, 8, 1, 1, 1]
    assert calls[5]["input"][0].startswith("Instruct: Retrieve relevant customer support documents")
    assert calls[5]["input"][0].endswith("\nQuery: Quais as formas de pagamento?")
    assert calls[6]["messages"][0]["content"] == GROUNDED_PROMPT
    assert "tools" not in calls[6]
    assert all("format" not in call for call in calls if "input" in call)
    for payload in (calls[6], calls[8]):
        evidence = json.loads(payload["messages"][1]["content"])["sources"]
        answer, uncited = payload["format"]["oneOf"]
        for schema in (answer, uncited):
            assert schema["type"] == "object" and schema["additionalProperties"] is False
            assert schema["required"] == ["decision", "response", "sources"]
            assert schema["properties"]["response"]["maxLength"] == 1600
        assert answer["properties"]["decision"]["enum"] == ["answer"]
        sources = answer["properties"]["sources"]
        assert sources["minItems"] == 1 and sources["maxItems"] == 6
        assert sources["items"]["enum"] == sorted(item["chunk_id"] for item in evidence)
        assert uncited["properties"]["decision"]["enum"] == ["clarify", "abstain"]
        assert uncited["properties"]["sources"] == {"const": []}
    assert len(app_logs.events("retrieval_ingestion")) == 1


@pytest.mark.parametrize("question", [
    "Como cancelar um pedido?",
    "Como faço para cancelar meu pedido que ainda não foi enviado?",
    "Qual é a política de devolução de um pedido?",
])
async def test_informational_order_policy_requests_use_only_grounded_chat(
    client: httpx.AsyncClient, transport: AsyncMock, question: str,
) -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return successful_embedding(request)
        payload = json.loads(request.content)
        assert "tools" not in payload
        assert payload["messages"][0]["content"] == GROUNDED_PROMPT
        return chat_reply('{"decision":"abstain","response":"Faltam evidências.","sources":[]}')

    transport.side_effect = handle
    response = await client.post(URL, json={"message": question})
    assert response.json() == {"response": ABSTENTION}
    assert transport.await_count == 7


@pytest.mark.parametrize("message,fragment", [
    ("Olá!", "Como posso ajudar"),
    ("Bom dia, tudo bem?", "Como posso ajudar"),
    ("Pedido 123 ou 456?", "único número"),
    ("Status do pedido 123? Use 456", "único número"),
    ("Status do pedido?", "Informe o número"),
    ("Cancele meu pedido 123.", "só posso consultar"),
    ("Como cancelar o pedido 123?", "só posso consultar"),
    ("Reembolse minha compra agora.", "não realizo operações"),
    ("Acesse minha conta.", "não realizo operações"),
    ("Pode cancelar minha compra?", "não realizo operações"),
    ("Quero o reembolso da compra.", "não realizo operações"),
    ("Quero rastreamento em tempo real.", "não realizo operações"),
])
async def test_guardrails_and_greetings_precede_rag(
    message: str, fragment: str, client: httpx.AsyncClient, transport: AsyncMock,
) -> None:
    response = await client.post(URL, json={"message": message})
    assert response.status_code == 200
    assert fragment in response.json()["response"]
    transport.assert_not_called()


async def test_authorized_lookup_is_exclusive_with_rag(
    client: httpx.AsyncClient, transport: AsyncMock, settings: Settings,
) -> None:
    transport.side_effect = [httpx.Response(200, json={"message": {"content": "", "tool_calls": [
        {"function": {"name": "get_order_status", "arguments": {"order_id": 123}}},
    ]}})]
    response = await client.post(URL, json={"message": "Pedido 123"})
    assert "pedido 123 está em transporte" in response.json()["response"]
    assert "tools" in json.loads(transport.await_args.args[0].content)
    assert "format" not in json.loads(transport.await_args.args[0].content)
    settings.support_tool_calling_enabled = False
    disabled = await client.post(URL, json={"message": "Pedido 123"})
    assert "desativada" in disabled.json()["response"]
    assert transport.await_count == 1


@pytest.mark.parametrize("decision,reply,expected", [
    ("clarify", "Seu pedido está em preparação ou já saiu?", "Seu pedido está em preparação ou já saiu?"),
    ("abstain", "internal text", ABSTENTION),
])
async def test_normal_outcomes_return_200(
    decision: str, reply: str, expected: str, client: httpx.AsyncClient, transport: AsyncMock, app_logs: ApplicationLogs,
) -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return successful_embedding(request)
        return chat_reply(json.dumps({"decision": decision, "response": reply, "sources": []}))

    transport.side_effect = handle
    response = await client.post(URL, json={"message": "Ainda não vi a movimentação no Pix."})
    assert response.status_code == 200 and response.json() == {"response": expected}
    assert app_logs.events("rag_execution")[0]["outcome"] == decision
    assert "rejection_reason" not in app_logs.events("rag_execution")[0]


@pytest.mark.parametrize("failure", ["schema_refused", "timeout", "invented_source"])
async def test_structured_chat_failure_is_safe_and_final(
    client: httpx.AsyncClient, transport: AsyncMock, app_logs: ApplicationLogs, failure: str,
) -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return successful_embedding(request)
        assert request.url.path == "/api/chat" and "format" in json.loads(request.content)
        if failure == "schema_refused":
            return httpx.Response(400, json={"error": "private-schema-rejection"})
        if failure == "timeout":
            raise httpx.ReadTimeout("private-timeout")
        return chat_reply('{"decision":"answer","response":"private-output","sources":["private-source"]}')

    transport.side_effect = handle
    response = await client.post(URL, json={"message": "private-question"})
    assert response.status_code == 503 and response.json() == UNAVAILABLE
    assert transport.await_count == 7
    [rag] = app_logs.events("rag_execution")
    [chat] = app_logs.events("inference_attempt")
    assert rag["request_id"] == chat["request_id"] == response.headers["X-Request-ID"]
    if failure == "invented_source":
        assert rag["outcome"] == "invalid_response"
        assert rag["rejection_reason"] == "source_outside_context"
    else:
        assert rag["outcome"] == "generation_failure" and "rejection_reason" not in rag
        assert chat["outcome"] == ("http_failure" if failure == "schema_refused" else "http_timeout")
    assert "private-" not in app_logs.getvalue()


async def test_external_cancellation_during_structured_chat_propagates(
    client: httpx.AsyncClient, transport: AsyncMock, app_logs: ApplicationLogs,
) -> None:
    async def cancel(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return successful_embedding(request)
        assert "format" in json.loads(request.content)
        raise asyncio.CancelledError

    transport.side_effect = cancel
    with pytest.raises(asyncio.CancelledError):
        await client.post(URL, json={"message": "Dúvida sobre a política"})
    assert transport.await_count == 7
    assert app_logs.events("rag_execution")[0]["outcome"] == "cancelled"
    assert not app_logs.events("support_deadline_exceeded")


@pytest.mark.parametrize("stage,outcome", [
    ("ingestion", "embedding_failure"), ("query", "embedding_failure"),
    ("chat", "generation_failure"), ("invalid", "invalid_response"),
])
async def test_technical_failures_are_safe_and_do_not_fall_back(
    stage: str, outcome: str, client: httpx.AsyncClient, transport: AsyncMock, app_logs: ApplicationLogs,
) -> None:
    async def fail(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            if stage == "invalid":
                return chat_reply("private generated output")
            return httpx.Response(500, text="private response")
        query = json.loads(request.content)["input"][0].startswith("Instruct:")
        if (stage == "ingestion" and transport.await_count == 2) or (stage == "query" and query):
            raise httpx.ConnectError("private connection detail")
        return successful_embedding(request)

    success = transport.side_effect
    transport.side_effect = fail
    response = await client.post(URL, json={"message": "private question"})
    assert response.status_code == 503 and response.json() == UNAVAILABLE
    assert transport.await_count == {"ingestion": 2, "query": 6, "chat": 7, "invalid": 7}[stage]
    assert "private" not in app_logs.getvalue()
    assert app_logs.events("rag_execution")[0]["outcome"] == outcome
    transport.side_effect = success
    transport.reset_mock()
    recovered = await client.post(URL, json={"message": "Aceita Pix?"})
    assert recovered.status_code == 200
    assert transport.await_count == (7 if stage == "ingestion" else 2)


@pytest.mark.parametrize("cancel_owner", [False, True])
async def test_single_concurrent_build_and_recovery_from_cancelled_owner(
    client: httpx.AsyncClient, transport: AsyncMock, cancel_owner: bool, app_logs: ApplicationLogs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    second_started = asyncio.Event()
    release = asyncio.Event()
    handle = transport.side_effect
    load_index = app.state.knowledge_index.get

    async def observe_load(settings: Settings, deadline: RequestDeadline) -> RetrievalIndex:
        if entered.is_set():
            second_started.set()
        return await load_index(settings, deadline)

    async def block_first(request: httpx.Request) -> httpx.Response:
        if transport.await_count == 1:
            entered.set()
            await release.wait()
        return await handle(request)

    transport.side_effect = block_first
    monkeypatch.setattr(app.state.knowledge_index, "get", observe_load)
    first = asyncio.create_task(client.post(URL, json={"message": "Aceita Pix?"}))
    await asyncio.wait_for(entered.wait(), timeout=2)
    second = asyncio.create_task(client.post(URL, json={"message": "Aceita cartão?"}))
    await asyncio.wait_for(second_started.wait(), timeout=2)
    assert transport.await_count == 1
    if cancel_owner:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    else:
        release.set()
        assert (await first).status_code == 200
    assert (await second).status_code == 200
    assert transport.await_count == (8 if cancel_owner else 9)
    assert [event["outcome"] for event in app_logs.events("retrieval_ingestion")] == (
        ["cancelled", "success"] if cancel_owner else ["success"]
    )


async def test_missing_local_source_is_a_safe_initialization_failure(
    client: httpx.AsyncClient, transport: AsyncMock, monkeypatch: pytest.MonkeyPatch, app_logs: ApplicationLogs,
) -> None:
    monkeypatch.setattr(pipeline, "load_documents", Mock(side_effect=FileNotFoundError("private path")))
    response = await client.post(URL, json={"message": "Aceita Pix?"})
    assert response.status_code == 503 and response.json() == UNAVAILABLE
    transport.assert_not_called()
    assert app_logs.events("rag_execution")[0]["outcome"] == "knowledge_unavailable"
    assert "private path" not in app_logs.getvalue()


async def test_configuration_change_rebuilds_index(
    client: httpx.AsyncClient, settings: Settings, transport: AsyncMock,
) -> None:
    assert (await client.post(URL, json={"message": "Aceita Pix?"})).status_code == 200
    settings.ollama_embedding_model = "other-embedding-model"
    assert (await client.post(URL, json={"message": "Aceita Pix?"})).status_code == 200
    assert transport.await_count == 14
    assert json.loads(transport.await_args_list[7].args[0].content)["model"] == "other-embedding-model"


@pytest.mark.parametrize("blocked_call", [1, 6, 7])
async def test_shared_request_deadline_cancels_rag_http(
    client: httpx.AsyncClient, transport: AsyncMock, settings: Settings, monkeypatch: pytest.MonkeyPatch,
    app_logs: ApplicationLogs, blocked_call: int,
) -> None:
    loop = asyncio.get_running_loop()
    now = loop.time()
    monkeypatch.setattr(loop, "time", lambda: now)
    settings.support_request_deadline_seconds = 10
    handle = transport.side_effect

    async def consume_budget(request: httpx.Request) -> httpx.Response:
        nonlocal now
        if transport.await_count == blocked_call:
            if blocked_call == 7:
                assert "format" in json.loads(request.content)
            now += 11
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            pytest.fail("Global deadline did not cancel the pending HTTP request")
        return await handle(request)

    transport.side_effect = consume_budget
    response = await client.post(URL, json={"message": "Aceita Pix?"})
    assert response.status_code == 503 and response.json() == UNAVAILABLE
    assert transport.await_count == blocked_call
    assert app_logs.events("rag_execution")[0]["outcome"] == "deadline_exceeded"
    assert app_logs.events("support_deadline_exceeded")[0]["request_id"] == response.headers["X-Request-ID"]


async def test_deadline_check_between_ingestion_batches(
    settings: Settings, transport: AsyncMock, client: httpx.AsyncClient,
) -> None:
    deadline = RequestDeadline(1, lambda: float(transport.await_count))
    with pytest.raises(SupportDeadlineExceededError):
        await app.state.knowledge_index.get(settings, deadline)
    assert transport.await_count == 1
    assert (await client.post(URL, json={"message": "Aceita Pix?"})).status_code == 200
    assert transport.await_count == 8
