import json
from copy import deepcopy
from unittest.mock import Mock

import httpx
import pytest

from app.config import Settings
from app.providers.llm_provider import ChatMessage, ChatProvider, ChatResponse, JsonObject, ToolCall
from app.providers.ollama_provider import OllamaProvider, OllamaResponseError
from app.tools import registry

pytestmark = pytest.mark.anyio


async def test_schema_is_per_call_and_cannot_be_combined_with_tools() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"message": {"content": "{}"}})

    messages = [ChatMessage("user", "Pergunta")]
    schema: JsonObject = {"type": "object", "additionalProperties": False}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider = OllamaProvider(Settings(), client)
        await provider.chat(messages, response_schema=schema)
        await provider.chat(messages)
        with pytest.raises(ValueError):
            await provider.chat(messages, registry.get_tool_definitions(), response_schema=schema)
    structured, ordinary = [json.loads(request.content) for request in requests]
    assert structured == {**ordinary, "format": schema}
    assert "format" not in ordinary and "tools" not in structured


async def test_chat_sends_tool_definitions_and_returns_text() -> None:
    tools = registry.get_tool_definitions()
    settings = Settings(ollama_model="custom:tag")

    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        assert json.loads(request.content) == {
            "model": "custom:tag",
            "messages": [{"role": "user", "content": "Olá"}],
            "tools": tools,
            "stream": False,
            "think": False,
            "options": {
                "num_predict": settings.ollama_max_output_tokens,
                "num_ctx": settings.ollama_context_window,
                "temperature": settings.ollama_temperature,
            },
        }
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "Olá!"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        provider: ChatProvider = OllamaProvider(settings, client)
        assert await provider.chat([ChatMessage("user", "Olá")], tools) == ChatResponse("Olá!")


@pytest.mark.parametrize("content", ["", "  Vou consultar o pedido.  "])
async def test_chat_parses_tool_calls_without_executing_or_validating_tool_arguments(
    content: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    execute_tool = Mock()
    monkeypatch.setattr(registry, "execute_tool", execute_tool)

    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "done": True,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "thinking": "private trace",
                    "tool_calls": [
                        {"function": {"name": "get_order_status", "arguments": {"order_id": True}}},
                        {"function": {"name": "unknown_tool", "arguments": {}}},
                    ],
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        response = await OllamaProvider(Settings(), client).chat(
            [ChatMessage("user", "Consulte o pedido.")], registry.get_tool_definitions()
        )

    assert response == ChatResponse(
        content,
        (ToolCall("get_order_status", {"order_id": True}), ToolCall("unknown_tool", {})),
    )
    execute_tool.assert_not_called()


async def test_chat_replays_assistant_calls_and_serializes_tool_results_without_mutation() -> None:
    tools = registry.get_tool_definitions()
    original_tools = deepcopy(tools)
    sent: list[JsonObject] = []
    calls = [
        {
            "id": "call-456",
            "function": {"name": "get_order_status", "arguments": {"order_id": 456}, "index": 0},
        },
        {"function": {"name": "get_order_status", "arguments": {"order_id": 999}, "index": 1}},
    ]

    def handle_request(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            return httpx.Response(
                200, json={"message": {"role": "assistant", "content": "", "tool_calls": calls}}
            )
        return httpx.Response(200, json={"message": {"content": "Consulta concluída."}})

    messages = [ChatMessage("system", "Use dados sintéticos."), ChatMessage("user", "Consulte.")]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        provider = OllamaProvider(Settings(), client)
        reply = await provider.chat(messages, tools)
        assert reply.tool_calls == (
            ToolCall("get_order_status", {"order_id": 456}, index=0, id="call-456"),
            ToolCall("get_order_status", {"order_id": 999}, index=1),
        )
        found: JsonObject = {
            "order_id": 456,
            "found": True,
            "status": "Em preparação",
            "estimated_delivery": "2026-12-10",
        }
        missing: JsonObject = {"order_id": 999, "found": False}
        history = [
            *messages,
            ChatMessage("assistant", reply.content, tool_calls=reply.tool_calls),
            ChatMessage("tool", found, tool_name="get_order_status", tool_call_id="call-456"),
            ChatMessage("tool", missing, tool_name="get_order_status"),
        ]
        original_history = deepcopy(history)

        assert await provider.chat(history, tools) == ChatResponse("Consulta concluída.")

    assert tools == original_tools
    assert history == original_history
    assert messages == original_history[:2]
    assert sent[0]["tools"] == sent[1]["tools"] == original_tools
    initial_messages = [
        {"role": "system", "content": "Use dados sintéticos."},
        {"role": "user", "content": "Consulte."},
    ]
    assert sent[0]["messages"] == initial_messages
    assert sent[1]["messages"] == [
        *initial_messages,
        {"role": "assistant", "content": "", "tool_calls": calls},
        {
            "role": "tool",
            "tool_name": "get_order_status",
            "tool_call_id": "call-456",
            "content": json.dumps(found, ensure_ascii=False),
        },
        {
            "role": "tool",
            "tool_name": "get_order_status",
            "content": json.dumps(missing, ensure_ascii=False),
        },
    ]


@pytest.mark.parametrize(
    "calls",
    [
        pytest.param(None, id="null-call-list"),
        pytest.param({}, id="object-instead-of-list"),
        pytest.param([None], id="null-call"),
        pytest.param([{}], id="missing-function"),
        pytest.param([{"function": "get_order_status"}], id="malformed-function"),
        pytest.param([{"function": {"arguments": {}}}], id="missing-name"),
        pytest.param([{"function": {"name": 123, "arguments": {}}}], id="non-string-name"),
        pytest.param([{"function": {"name": "", "arguments": {}}}], id="empty-name"),
        pytest.param([{"function": {"name": "bad name", "arguments": {}}}], id="name-with-space"),
        pytest.param([{"function": {"name": "example"}}], id="missing-arguments"),
        pytest.param([{"function": {"name": "example", "arguments": None}}], id="null-arguments"),
        pytest.param([{"function": {"name": "example", "arguments": []}}], id="array-arguments"),
        pytest.param([{"function": {"name": "example", "arguments": "{}"}}], id="encoded-arguments"),
        pytest.param(
            [{"function": {"name": "example", "arguments": {}, "index": True}}], id="boolean-index"
        ),
        pytest.param(
            [{"id": 123, "function": {"name": "example", "arguments": {}}}], id="invalid-call-id"
        ),
        pytest.param(
            [{"function": {"name": "example", "arguments": {}}}, None], id="partly-valid-list"
        ),
    ],
)
async def test_chat_rejects_malformed_tool_calls_even_with_text(calls: object) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"message": {"content": "Texto válido.", "tool_calls": calls}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError):
            await OllamaProvider(Settings(), client).chat([ChatMessage("user", "Olá")])


@pytest.mark.parametrize(
    ("content", "completion"),
    [
        pytest.param("", {"done": False}, id="unfinished"),
        pytest.param("", {"done": True, "done_reason": "length"}, id="token-limit"),
        pytest.param("<THINK>internal</THINK>", {"done": True}, id="thinking-markup"),
    ],
)
async def test_chat_rejects_incomplete_or_hidden_text_responses_even_with_tool_calls(
    content: str, completion: JsonObject
) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                **completion,
                "message": {
                    "content": content,
                    "tool_calls": [{"function": {"name": "example", "arguments": {}}}],
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError):
            await OllamaProvider(Settings(), client).chat([ChatMessage("user", "Olá")])


async def test_chat_rejects_non_json_numbers() -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"message": {"content": "Hello", "extra": NaN}}')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError, match="invalid JSON"):
            await OllamaProvider(Settings(), client).chat([ChatMessage("user", "Olá")])


@pytest.mark.parametrize("content", ["", "Vou consultar o pedido."])
async def test_generate_response_rejects_unexpected_tool_calls(content: str) -> None:
    def handle_request(request: httpx.Request) -> httpx.Response:
        assert "tools" not in json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": content,
                    "tool_calls": [{"function": {"name": "get_order_status", "arguments": {}}}],
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        with pytest.raises(OllamaResponseError, match="text-only request"):
            await OllamaProvider(Settings(), client).generate_response("Olá")
