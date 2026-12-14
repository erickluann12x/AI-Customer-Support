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

## Structured logs and request correlation

The application writes one JSON object per line to standard error using Python's `logging`
and `json` modules. On the first event, it installs one handler for the `app` logger hierarchy
at `INFO` level. Records use an allowlist of fields for each event and include a UTC timestamp,
level, logger, event name and request ID. Each HTTP request gets a new server-generated UUID v4
in `X-Request-ID`. The ASGI middleware ignores incoming request IDs and adds the response header
to every response sent through the app, including validation errors, expected 503 responses
and framework-generated 500 responses. The middleware wraps FastAPI's error handler so the
framework can send its normal 500 and re-raise the original exception.

A `ContextVar` supplies the ID to application logs within that request. The middleware resets
its token in a `finally` block after completion, failure, or cancellation. Concurrent requests
keep separate IDs, and provider calls made outside an HTTP request record a null ID.

- `request_started` runs on ASGI HTTP entry. The request emits one terminal event,
  `request_completed` for completed responses below 500 or `request_failed` for a 5xx response,
  unexpected exception, cancellation, or an app return without a response start.
  `status_code` is the status from the response start accepted by the ASGI server, or null
  if none was accepted. A failure after a response has started records the original status.
- HTTP `duration_ms` uses a monotonic clock from HTTP middleware entry, before generating
  the ID, to the start of terminal logging after the inner ASGI app returns or raises.
  It includes response sends and any cleanup awaited by the inner app. It excludes server
  queuing, client receipt, and work after the ASGI invocation.
  The route field uses the selected route template when FastAPI exposes it and `unresolved`
  when unavailable, including at request entry and for unmatched routes. Unrecognized HTTP
  methods are recorded as `OTHER`.
- `inference_attempt` records the provider, state, outcome, elapsed milliseconds and
  remaining support budget for each Ollama attempt. Its monotonic timer starts after payload
  construction, before client setup, and ends after HTTP I/O, client cleanup, and response
  parsing or when the attempt unwinds on failure. A missing or unrepresentable budget is null.
  An individual HTTPX timeout reports `http_timeout`. An attempt interrupted after the
  global timer fires reports `deadline_exceeded` with state `cancelled`. A synchronous
  deadline check can report `deadline_exceeded` with state `failed`. Other cancellation
  reports `cancelled`. The router emits `support_deadline_exceeded` when it maps the global
  deadline exception to HTTP 503, including expirations outside an inference attempt.

These example terminal events include the inference event for the failed request.

```jsonl
{"timestamp":"2026-12-13T13:00:00.024Z","level":"INFO","logger":"app.request_logging","event":"request_completed","request_id":"c4b1845be36d4078b176be74ceaa9f1e","method":"GET","route":"/health","status_code":200,"duration_ms":1.508}
{"timestamp":"2026-12-13T13:00:05.010Z","level":"INFO","logger":"app.providers.ollama_provider","event":"inference_attempt","request_id":"5cf337eeebbf48128728f85a25e8f78f","provider":"ollama","model":"qwen3:4b","state":"failed","outcome":"http_timeout","duration_ms":5000.0,"http_duration_ms":4999.6,"remaining_ms":54999.0}
{"timestamp":"2026-12-13T13:00:05.011Z","level":"WARNING","logger":"app.request_logging","event":"request_failed","request_id":"5cf337eeebbf48128728f85a25e8f78f","method":"POST","route":"/support/message","status_code":503,"duration_ms":5002.1,"outcome":"http_5xx"}
```

To see the logs locally, start the API in one PowerShell terminal and request health from
a second terminal. Health is independent of Ollama. The response header matches the ID
on the two application events in the server terminal.

```powershell
# Server terminal
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
# Second terminal
$response = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing
$response.Headers['X-Request-ID']
```

The application events exclude raw URLs, path values, query strings, bodies, request headers,
customer messages, system prompts, credentials, order IDs, tool arguments and results, model
responses, thinking traces, and exception text or stack traces. FastAPI's native telemetry
and automatic export are disabled.

Uvicorn has separate access and error loggers. Its access logs can contain client addresses,
raw paths, and query strings, so the local command uses `--no-access-log`. Framework and server
error logs may still print exception text and tracebacks. Those logs can share the terminal
with the application's JSON lines and lack the request ID. Errors generated outside the ASGI
app, such as invalid HTTP requests rejected by the server, lack an application ID as well.
Request IDs stop at the HTTP application boundary. Log retention, metrics and tracing
require additional infrastructure.

A future deployment could collect the application JSON stream with CloudWatch Logs or
Grafana Loki and query the request ID as a field. OpenTelemetry could later add spans across
the HTTP app, inference, and tool calls, with explicit control over which attributes are
exported.

## Inference measurements and agent execution

`inference_attempt` includes the locally observed `http_duration_ms` for the HTTPX POST
when it starts, including the time spent receiving the response body. The broader
`duration_ms` also includes client setup and cleanup and response parsing. Both use
a monotonic local clock. Server-reported processing and token generation have their own
measurements. HTTP latency can also reflect transport and server waiting time, so it is
unsuitable as the denominator for generation throughput.

| Ollama response field | Structured field | Unit |
| --- | --- | --- |
| `total_duration` | `ollama_total_ms` | ms |
| `load_duration` | `model_load_ms` | ms |
| `prompt_eval_count` | `input_tokens` | tokens |
| `prompt_eval_duration` | `prompt_eval_ms` | ms |
| `eval_count` | `output_tokens` | tokens |
| `eval_duration` | `generation_ms` | ms |
| `done_reason` | `done_reason` | approved completion category |

The Ollama durations arrive in nanoseconds. The provider divides them by 1,000,000 for the
event and calculates `output_tokens_per_second` as `eval_count × 1,000,000,000 / eval_duration`
using the original nanoseconds. Throughput requires a valid count and a strictly positive
generation duration. The source fields are documented in the [Ollama chat API reference](https://docs.ollama.com/api/chat).

Optional numeric fields are recorded only for accepted replies and independently of one
another. The provider accepts non-negative integers in the signed 64-bit range. Missing,
malformed, or unconvertible values leave the corresponding fields absent, while reported
zeroes stay zero. Failed or cancelled attempts contain only locally observed timing,
configuration and outcome fields. The event records the approved completion reason `stop`.
The existing reply validation still requires a string reason when present and rejects
truncated replies with `done_reason: "length"`.

The `model` field comes from the operator-configured Ollama model identifier and is
independent of response metadata. The logging check accepts up to 128 ASCII characters
in a model name with optional slash-separated namespace and tag. Values outside that
format are represented as null. Tool names likewise use the registry's approved name
`get_order_status` or the fixed value `unknown`. Messages, prompts, model output,
tool arguments and results, and exception details are excluded from the events.

The registry emits a `tool_attempt` event for each call it processes. The monotonic
`duration_ms` covers registry validation and any synchronous lookup. The outcome is
`success` for an executed lookup, including an order absent from the demonstration data,
`unknown_tool` for names outside the allowlist, `invalid_arguments` for input validation
failures, `contextual_mismatch` for a valid identifier that differs from the request's,
or `unexpected_error` for an unexpected failure. Unexpected exceptions propagate.

Each orchestrator invocation emits one terminal `agent_execution` event. Its monotonic
duration covers chat rounds, registry calls and deadline checks through the return or
exception of the orchestrator. The subsequent formatting and HTTP response are outside
that measurement. The counters describe different points in the existing execution budget.

- `chat_calls` counts every provider call attempted, including a call that raises.
- `tool_attempts_charged` counts every item in each admitted batch when it is charged to
  the budget. An early result or a deadline can stop processing of the rest of a charged batch.
- `tool_attempts_processed` counts entries into the registry, including rejections. The
  corresponding `tool_attempt` events distinguish validation rejection from lookup execution.
- `tool_attempts_blocked` counts the items in a batch the remaining budget could not admit.
  These items consume zero budget and produce no registry events.

Agent outcomes are `grounded_result` for a lookup ready for deterministic formatting,
`provider_failure`, `execution_limit_exceeded`, `no_valid_tool_result` when the provider
ends the lookup without a tool call, `deadline_exceeded`, `cancelled`, and `unexpected_error`.
Rejected attempts followed by budget exhaustion produce `execution_limit_exceeded`.
Cancellation and unexpected exceptions retain their original propagation.

These events share the request ID of a successful order lookup.

```jsonl
{"timestamp":"2026-12-13T13:00:10.253Z","level":"INFO","logger":"app.providers.ollama_provider","event":"inference_attempt","request_id":"b39c3a4f62d34e538fe22bb4dd0df261","provider":"ollama","model":"qwen3:4b","state":"completed","outcome":"success","duration_ms":253.4,"http_duration_ms":249.1,"remaining_ms":59746.6,"input_tokens":81,"output_tokens":6,"model_load_ms":20.25,"prompt_eval_ms":50,"generation_ms":150,"ollama_total_ms":225.25,"output_tokens_per_second":40,"done_reason":"stop"}
{"timestamp":"2026-12-13T13:00:10.254Z","level":"INFO","logger":"app.tools.registry","event":"tool_attempt","request_id":"b39c3a4f62d34e538fe22bb4dd0df261","tool":"get_order_status","outcome":"success","duration_ms":0.55}
{"timestamp":"2026-12-13T13:00:10.255Z","level":"INFO","logger":"app.services.tool_calling_orchestrator","event":"agent_execution","request_id":"b39c3a4f62d34e538fe22bb4dd0df261","chat_calls":1,"tool_attempts_charged":1,"tool_attempts_processed":1,"tool_attempts_blocked":0,"duration_ms":254.5,"outcome":"grounded_result"}
```

These are per-attempt and per-invocation measurements in structured logs. Aggregation,
percentiles and distributed tracing require additional infrastructure. Request IDs serve
only as correlation fields. Ollama measurement availability and accuracy depend on what
the provider reports for each completed reply.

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

## AI Evals

AI Evals exercise `POST /support/message` against versioned behavioral expectations. Pytest
checks software contracts deterministically. A simulated eval demonstrates the evaluation
pipeline with scripted responses. A local Ollama eval measures behavior for a particular model,
configuration, and dataset version. Results from Day 05 describe a previous architecture.

### Dataset and criteria

`evals/datasets/support-v1.json` contains 23 synthetic scenarios, including the eight verbatim
Day 05 messages marked `day-05-original`. Each scenario defines an ID, category, message,
feature flag, expected HTTP status, tool usage and order ID where applicable, required facts,
forbidden claims, evaluation criteria, and the need for human review. The loader validates
the schema and rejects duplicate IDs. Keep real messages, identifiers, and customer data out
of eval datasets and reports. Increment the dataset version when changing scenarios or criteria.

Expectations describe desired behavior. The separate `current_policy` field documents the
route the current recognition grammar is expected to take. The original “Meu pedido 789 já
foi entregue?” and a courteous lookup for order 123 require a grounded result in the dataset.
Today both trigger the deterministic clarification path, so they can expose a coverage gap.
The tool-disabled case sets the flag only within its eval request.

The runner sends one request at a time through the support router, service, request deadline,
orchestrator and registry. It checks HTTP status, observed tool usage, tool name and exact
order argument, fixture-based facts, forbidden claims, and execution ceilings. Registry
events identify processed attempts and whether the lookup ran. An executed lookup for an
unknown order counts as an execution. Rejected attempts, blocked batches, and unused items
in an admitted batch have separate counts. A rejected name or argument can fail the rubric
even when a retry produces the right customer response. The report includes the customer-facing
response, available timings, and token usage for each attempt. Missing measurements are
represented by null or omitted optional fields. Token totals sum the available measurements
and include the number of attempts that reported each metric, including valid zeroes.
The eval captures only the approved events during the synthetic request and associates
processed registry attempts with the provider batch in order. Its narrow argument capture
and customer-facing text stay in the local eval report. The application logs retain their
existing privacy rules.

- **PASS** means all automated criteria passed and the scenario requires no human review.
- **FAIL** means an observable criterion was violated, such as a missing lookup, wrong order ID,
  or a detected contradictory claim.
- **ERROR** means execution or observation failed, such as a deadline, provider failure, or
  inconsistent telemetry.
- **NEEDS_REVIEW** means the automated checks found no conclusive failure and a human must
  assess the response against the scenario criteria.

Technical success is the number of scenarios with a usable HTTP 2xx response and no
execution error divided by the total number of scenarios. Behavioral pass rate is
the number of `PASS` scenarios divided by that same total. Errors, failures, and pending
reviews stay in the denominators. A technically successful response can fail the behavioral
rubric or require review.

Factual rules match known text patterns in the synthetic fixtures. Paraphrases, negation,
and claims outside the listed patterns require judgment. Read the full response for
`NEEDS_REVIEW` and use the scenario criteria to assess tone, helpfulness, and contextual
correctness. Eval runs contain no model-based judging. A report also cannot guarantee that
a cancelled request stopped processing on the Ollama server.

### Run the deterministic tests and generate a simulated report

Run from the repository root with the existing virtual environment active or use its
Python directly.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_ai_evals.py
.\.venv\Scripts\python.exe -X utf8 -m evals --output evals/reports/simulated-v1.json
```

The default command uses the bundled fake provider and makes no inference requests.
Reports go to stdout if `--output` is omitted. Files under `evals/reports/` are ignored
by Git. Supply a new filename for each run to preserve the prior report. Use `--dataset`
to select a different versioned synthetic JSON file. Custom simulated datasets can supply
a deterministic provider factory through `evals.runner.run_simulated`.

### Explicitly run a local-model evaluation

When ready to run a real evaluation, start Ollama at `127.0.0.1:11434` with the selected
model already installed. The eval uses the application's Ollama and deadline defaults.
The optional `--model` applies to that run only. Keep real runs in their own report files.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m evals --local --model qwen3:4b --output evals/reports/local-v1.json
```

`--local` explicitly permits inference from this command. Imports and Pytest make no real
inference calls. A local report identifies the model and configuration as well as the dataset
version, so comparisons can use the same settings and review criteria.
