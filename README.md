# AI Customer Support

An AI customer support application developed as part of the 100 Days of Software & AI Engineering challenge.

The project is a layered Python 3.14 monolith with FastAPI, Pydantic, and Pytest. The support
endpoint uses a local Ollama provider, and `GET /health` is independent of the provider.

## Local setup

From the repository root, create the virtual environment with Python 3.14.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install . --group dev
.\.venv\Scripts\python.exe -m pip check
```

The `dev` group adds Pytest. To install the project with only production dependencies, run `.\.venv\Scripts\python.exe -m pip install .` from the same directory.

On macOS and Linux, use `python3.14 -m venv .venv` and run the pip commands with `.venv/bin/python`.

## Tool calling

`SUPPORT_TOOL_CALLING_ENABLED` defaults to `false`. In this mode, `POST /support/message`
uses the existing text-only prompt. With `true`, the dependency injects an adapter into
`SupportService` through the same `LLMProvider` contract. The adapter starts each request with a
tool-aware system prompt and the user message. `ToolCallingOrchestrator` uses structured chat and
the allowlisted registry, with up to three chat calls and two tool call attempts per request.

`get_order_status` is the only available tool. It accepts a positive integer and reads in-memory
synthetic demonstration data. Order `123` has a delivery estimate, `789` has no estimate, and
`999` is absent from the data. An estimate is not a delivery guarantee. The demo has no access to
real customer accounts or orders.

### Local PowerShell test

With Ollama already running on `127.0.0.1:11434` and the default model `qwen3:4b` available
locally, start the API from the repository root. The environment variable is scoped to this
PowerShell session and takes precedence over the local `.env` file.

```powershell
$env:SUPPORT_TOOL_CALLING_ENABLED = 'true'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell session, check health and exercise the three lookup outcomes and a request
with a missing identifier.

```powershell
$api = 'http://127.0.0.1:8000'
Invoke-RestMethod "$api/health"
$messages = @(
    'Status do pedido 123?',
    'Status do pedido 789?',
    'Status do pedido 999?',
    'Qual o status do meu pedido?'
)
foreach ($message in $messages) {
    Invoke-RestMethod "$api/support/message" -Method Post -ContentType 'application/json' `
        -Body (@{ message = $message } | ConvertTo-Json -Compress)
}
```

To resume the text-only flow, stop the API, set `$env:SUPPORT_TOOL_CALLING_ENABLED = 'false'`,
and restart it.

Automated tests verify that synthetic tool results reach the model request using fake providers or
simulated HTTP responses. Evaluate real local inference before enabling the flag by default. Check
whether the model calls the tool when appropriate, asks for the identifier when needed, and reports
the results accurately. The prompt provides behavioral guidance. The registry and orchestrator
enforce tool access, argument validation, and execution limits.
