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

## Support request deadline

`SUPPORT_REQUEST_DEADLINE_SECONDS` defaults to `60` and accepts positive, finite seconds,
including fractions. One monotonic deadline starts when the support route begins processing,
after request parsing, validation, and dependency setup. It covers both support modes, all chat
rounds, tool decisions and execution, and constructing the response object. Server queuing,
response serialization and transmission, and `/health` are outside this scope.

The active support path uses `asyncio.timeout_at()` and `httpx.AsyncClient`. On expiration,
the application cancels pending asynchronous Ollama I/O and returns the same generic HTTP 503
used for other expected support failures. `OLLAMA_TIMEOUT_SECONDS` still limits individual HTTPX
phases such as connection and reads. Those timeouts have a separate internal error category.
The tool and chat attempt ceilings still apply. Caller cancellation propagates. HTTP cancellation
stops waiting for Ollama locally. The Ollama server may continue generating after disconnect.
Synchronous work, including parsing, the in-memory lookup and formatting, cannot be interrupted
mid-operation. Deadline checks stop further work at these boundaries and reject late responses.
Cancellation and resource cleanup are cooperative, so cleanup can finish after the deadline.

Enable standard Python `INFO` logging for `app.providers.ollama_provider` and `app.routers.support`
to see `inference_attempt` and `support_deadline_exceeded` events. Inference events record the
provider, state, safe outcome category, duration and remaining budget in milliseconds when
available. They omit message and prompt content, tool inputs and results, credentials, raw HTTP
bodies, thinking traces, and exception details.

## Tool calling

`SUPPORT_TOOL_CALLING_ENABLED` defaults to `false`. In this mode, `POST /support/message`
returns a fixed capability message for recognized order lookups. General support uses the
text-only prompt in either mode, without advertising any tools. With `true`, a recognized order
lookup with one valid identifier is sent to the model with the `get_order_status` tool definition.
The model must request the tool with that same identifier. The registry validates the tool name,
strict arguments, and identifier match before calling the lookup function.

The first valid tool result ends the loop. The application formats the reply from the synthetic
data, typically after one model call. Order `123` has a delivery estimate, `789` is delivered
with no estimate, and `999` is absent. Delivery estimates are labeled as such, with no guarantee.
A rejected tool call consumes an attempt and can be retried while budget remains. The ceilings
are three chat calls and two tool attempts per request. At the default limits, a correction
can use one additional model call. A direct model reply during a lookup, exhausted budget, or
provider failure results in the existing generic HTTP 503.

### Supported Portuguese lookup requests

Recognition uses the whole message, ignoring letter case and collapsing whitespace. Each of
the following forms accepts one optional terminal `?`, `.` or `!`. Alternatives within brackets
indicate literal choices. The identifier goes after `pedido`.

- `pedido`
- `status [do | de | do meu] pedido`, optionally preceded by `qual o` or `qual é o`
- `previsão de entrega [do | de | do meu] pedido`, optionally preceded by `qual a` or `qual é a`
  (`previsao` also works)
- `[onde está | onde esta | cadê | cade] [o meu | o | meu] pedido`
- `[consulte | consultar | rastreie | rastrear] [o meu | o | meu] pedido` (the second group is optional)

Use a space, `#`, `número` or `numero`, or a spaced `nº`, `n°` or `no` (optionally followed by
a period) before the identifier. The identifier is one to six ASCII digits with a positive value.
Leading zeroes are accepted. Examples include `pedido 123`, `Cadê meu pedido #123?` and
`Qual é a previsão de entrega do pedido nº 123?`.

With tools enabled, a supported phrase without an identifier asks for it directly. Messages
that mention a pedido and resemble a lookup but fall outside the supported syntax ask for one
identifier in a separate message. This includes multiple identifiers, extra clauses, unrelated
numbers alongside the lookup, and formatted dates or phone numbers. Order messages mentioning
cancellation, refunds, reversals, or returns get a fixed limitation response. These responses
use no model calls. The application never picks an identifier out of an otherwise unsupported
message, and messages routed to general support cannot execute a lookup.

This limited recognition cannot detect every order-related request or prevent every hallucination
in unrestricted natural language. A number explicitly labeled as an order identifier in the
supported syntax is treated as such. Matching it to a tool argument is a scope check for the
synthetic demonstration. Real customer data would require authorization based on customer identity.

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

Automated tests use fake providers or simulated HTTP responses. They verify the model-driven
tool request, rejection of mismatched identifiers before lookup, and deterministic formatting of
synthetic results. Evaluate real local tool selection before enabling the flag by default.
