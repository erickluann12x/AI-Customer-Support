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
after request parsing, validation, and dependency setup. It covers all support paths, all chat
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
returns a fixed capability message for recognized order lookups. With RAG disabled, general
support uses the text-only prompt. With tool calling enabled, a recognized order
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
cancellation, refunds, reversals, or returns get a fixed limitation response, except for the
restricted informational questions described in the RAG section. These order guardrail responses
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

## Vector similarity fundamentals

An embedding represents an input, such as a support question or a document, as a vector
of numbers produced by a model. Its dimensionality is the number of components. Vectors
produced by the same model can be compared to estimate how closely their inputs relate.

Cosine similarity divides the dot product by the product of the two Euclidean norms.
It compares direction on a scale from `-1` (opposite directions) through `0` (orthogonal)
to `1` (same direction). A zero vector has no direction, so its cosine similarity is
undefined. The score describes an angle and has no probability calibration.

`app.retrieval.vector_math` provides standard-library operations for comparing vectors
as a foundation for future retrieval. This example uses synthetic vectors.

```python
from app.retrieval.vector_math import cosine_similarity, dot_product, vector_norm

a = [3, 4]
b = [0, 5]
print(dot_product(a, b))        # 20.0
print(vector_norm(a))           # 5.0
print(cosine_similarity(a, b))  # 0.8
```

## In-memory top-k vector search

Vector search retrieves entries whose embeddings are closest to a query embedding under a
chosen metric. `search_top_k` scores every stored vector by cosine similarity, sorts the
scores from highest to lowest, and returns up to `k` results. Ties keep the input order.
Cosine scores measure angular alignment and have no probability calibration. A top-k result
can still be irrelevant, especially when the collection has no good match.

```python
from app.retrieval.vector_search import VectorEntry, search_top_k

entries = [
    VectorEntry("orthogonal", [0, 1]),
    VectorEntry("aligned", [1, 0]),
    VectorEntry("opposite", [-1, 0]),
]
results = search_top_k([1, 0], entries, k=2)
print([(result.entry_id, result.score) for result in results])
# [('aligned', 1.0), ('orthogonal', 0.0)]
```

Here `N` is the number of stored vectors, `d` is the embedding dimensionality, and `k` is
the requested result count. Each comparison takes `O(d)` time. Scoring takes `O(Nd)` time
for a nonempty collection, and an empty collection still takes `O(d)` to validate the query.
Sorting takes `O(N log N)` time in the worst case, and taking the first results costs
`O(min(k, N))`. The search uses `O(N)` auxiliary space for scores, ID validation, and sorting.

Exact search here exhaustively scores the collection. This is simple for small datasets,
while scanning and sorting the whole collection can become expensive as it grows. A bounded
min-heap could keep only the best `min(k, N)` candidates and reduce ranking time to
`O(N log(min(k, N) + 1))`, including ordering the selected results, while still scoring every
vector. Approximate search can inspect fewer candidates by using an index and may miss some
of the true nearest neighbors.

## Batch embeddings

A generative LLM produces tokens for tasks such as answering a support question. An
embedding model maps text to a numeric vector that can be compared with other vectors
for retrieval. `app.providers.embedding_provider.EmbeddingProvider` defines the async
batch interface `embed(texts: Sequence[str]) -> tuple[tuple[float, ...], ...]`, independent
of the model or transport. Use the same method for one text or multiple texts.

- Pass a nonempty sequence of nonblank strings, such as a list or tuple. The provider
  receives each string as given, preserving case, whitespace, and Unicode.
- The result contains exactly one vector per input in the same order, including repeated
  inputs. Both the result and each vector are tuples. Each vector has at least one
  component, contains finite floats, and has nonzero magnitude. Vectors produced by
  a given embedding configuration have the same dimensionality.
- Implementations can use `validate_embedding_inputs` to snapshot and validate input, and
  `validate_embedding_outputs` to check the response count and vectors and convert valid
  integers and floats to immutable float tuples. Invalid arguments raise
  `EmbeddingInputError` and invalid results raise `EmbeddingResponseError`. Both derive
  from `EmbeddingProviderError`, the base for expected provider failures.

Stored document embeddings and query embeddings must come from compatible embedding
configurations. Use the same model revision and compatible encoding settings, including
output dimension and any model-specific document and query modes. Equal dimensionality alone
does not establish compatibility.

This example can be run from the repository root. It embeds the documents in one batch,
associates each vector with its document ID, then embeds the query in a batch of one.

```python
import asyncio

from app.retrieval.vector_search import VectorEntry, search_top_k
from tests.fake_embedding_provider import FakeEmbeddingProvider


async def main() -> None:
    documents = {
        "returns": "How returns work",
        "delivery": "Delivery estimates",
        "tracking": "How to track an order",
    }
    query = "Where is my order?"
    provider = FakeEmbeddingProvider({
        documents["returns"]: [0, 1],
        documents["delivery"]: [3, 4],
        documents["tracking"]: [2, 0],
        query: [1, 0],
    })

    vectors = await provider.embed(tuple(documents.values()))
    entries = [
        VectorEntry(entry_id, vector)
        for entry_id, vector in zip(documents, vectors, strict=True)
    ]
    (query_vector,) = await provider.embed([query])
    results = search_top_k(query_vector, entries, k=2)
    print([result.entry_id for result in results])  # ['tracking', 'delivery']


asyncio.run(main())
```

The test-only provider uses exact fixture lookup and can raise a configured failure. Unknown
texts raise `EmbeddingProviderError`. The handpicked vectors exercise ordering and cosine
ranking. They carry no learned semantic information and cannot assess retrieval quality.

### Local Ollama embedding adapter

`app.providers.ollama_embedding_provider.OllamaEmbeddingProvider` implements the async
`EmbeddingProvider` contract using HTTPX. The support provider sends messages to
`POST /api/chat` to generate a reply. The embedding adapter sends texts to `POST /api/embed`
to obtain vectors. The adapter can be called directly and is used by the support endpoint
when RAG is enabled. [Ollama embed API reference](https://docs.ollama.com/api/embed)

| Setting | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Embedding model identifier, with at least one character and no whitespace. |
| `OLLAMA_EMBEDDING_TIMEOUT_SECONDS` | `60` | Positive, finite timeout per HTTPX operation phase. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Shared Ollama base URL, restricted to loopback without credentials, query, or fragment. |

Each valid batch makes one POST with an input list, including when it contains just one text.
Text values and ordering are preserved. The adapter sends `truncate: false`, so inputs exceeding
the model's context window produce an Ollama error. The adapter sends the batch as supplied.

```json
{"model":"qwen3-embedding:0.6b","input":["Returns policy","Delivery estimates"],"truncate":false}
```

The adapter validates the response object and returns immutable vectors in the order supplied by
Ollama. It requires one finite, nonempty, nonzero vector per text and a consistent dimension
within the batch. Use compatible embedding configurations for document and query vectors.
Batch dimensional consistency alone provides no guarantee of compatibility across models or
model revisions, even when the dimensions match. Regenerate document vectors when changing to
an incompatible configuration.

Callers can catch `EmbeddingProviderError` for expected failures. `EmbeddingInputError` is raised
before transport. `OllamaEmbeddingConnectionError`, `OllamaEmbeddingTimeoutError`, and
`OllamaEmbeddingHTTPError` distinguish connection, timeout, and HTTP failures.
`EmbeddingResponseError` covers unreadable or invalid responses. These errors use fixed messages.
The adapter propagates caller cancellation and unexpected programming errors. It disables redirects
and adds no retries. Internally created clients disable environment proxies and close on exit.
Callers retain ownership of injected clients and control their transport configuration.

`embedding_attempt` is emitted once per valid batch attempt. It records `provider`, the
sanitized configured `model`, `duration_ms`, `batch_size`, and `outcome`. `embedding_dimensions`
is recorded after successful validation. Valid nonnegative integer metrics `prompt_eval_count`
and `load_duration` from Ollama become `input_tokens` and `model_load_ms`, respectively. Load time
is converted from nanoseconds to milliseconds. Missing or invalid optional metrics are omitted.
The request ID comes from the current HTTP request context, or is `null` outside a request.

```json
{"event":"embedding_attempt","request_id":null,"provider":"ollama","model":"qwen3-embedding:0.6b","duration_ms":25.4,"batch_size":2,"embedding_dimensions":2,"input_tokens":8,"model_load_ms":1.5,"outcome":"success"}
{"event":"embedding_attempt","request_id":null,"provider":"ollama","model":"qwen3-embedding:0.6b","duration_ms":4.1,"batch_size":2,"outcome":"connection_failure"}
```

The examples use simulated dimensions and timings and omit the standard timestamp, level, and
logger fields. The event excludes input texts, vectors, response bodies, and exception details.

#### Future manual validation

Start Ollama in a separate terminal with `ollama serve` if it is not already running. With the
defaults above, run these commands from the repository root to install the model and send a
two-text batch through the adapter. The Python command prints only the vector dimensions.
[Ollama model card](https://ollama.com/library/qwen3-embedding:0.6b)

```powershell
ollama pull qwen3-embedding:0.6b
.\.venv\Scripts\python.exe -c "import asyncio; from app.config import load_settings; from app.providers.ollama_embedding_provider import OllamaEmbeddingProvider; batch = asyncio.run(OllamaEmbeddingProvider(load_settings()).embed(['Returns policy', 'Delivery estimates'])); print([len(vector) for vector in batch])"
```

The automated tests use HTTPX `MockTransport` and require neither Ollama nor an installed model.

## Synthetic knowledge base and retrieval labels

The `knowledge_base/` directory contains eight fictional policies in Brazilian Portuguese.
The file stems are the stable document IDs.

| Document ID | Subject |
| --- | --- |
| `account-access` | Password recovery and account access |
| `cancellation` | Orders before and after dispatch |
| `customer-support` | Support channels, hours, and case tracking |
| `exchanges` | Defective or incorrect items and replacements |
| `payments` | Payment methods and confirmation |
| `refunds` | Refund approval, settlement, and timing |
| `returns` | Returns due to a change of mind |
| `shipping-delivery` | Estimates, tracking, and delivery attempts |

`app.retrieval.knowledge_base.load_documents()` reads an explicit list of local Markdown files
relative to the bundled `knowledge_base` package. It accepts UTF-8 with an optional BOM and
returns frozen `Document` objects in filename order. Each document contains its ID, source
filename, and text. The loader rejects missing files, invalid UTF-8, empty content, null
characters, and duplicate IDs. It takes no path argument and performs no recursive discovery.

`chunk_documents()` defaults to a maximum of 480 Python characters per chunk. It starts a new
section at each ATX heading (`#` through `######`) and tracks its parent headings. Heading lines
remain in the chunk text and the heading path in metadata omits the Markdown markers. A section
before the first heading has an empty path. Within a section, the chunker packs whole paragraphs
while they fit. It splits oversized paragraphs at whitespace and splits individual words by
character when needed. It normalizes line endings, trims paragraph and chunk edges, and joins
packed paragraphs with two newlines. Internal line breaks and spacing within each piece are
preserved. Chunks have no overlap. The heading path stays attached to each piece of a split section.

Each frozen `Chunk` contains an ID such as `returns:0003`, its parent document ID, the
source filename, the heading path, a one-based position within the document, and the text.
IDs are reproducible for the same inputs, algorithm, and size limit. Edits or a limit change
can shift later positions. Chunking takes linear time in the total input characters and uses
linear space including its output. The size limit counts Unicode code points, including
retained Markdown and whitespace. Model token counts and context windows depend on the model.

`evals/datasets/retrieval-v1.json` is a versioned set of 30 manually labeled queries covering
direct questions, paraphrases, closely related policies, multi-document answers, ambiguous
questions, and unsupported requests. Each case records an ID, query, category, relevant
document IDs, optional expected headings, a flag for whether the available knowledge is
sufficient, and a rationale. Ambiguous queries retain multiple plausible documents even when
they need clarification. Unsupported cases have empty relevance lists. `load_retrieval_dataset()`
validates the schema, duplicate IDs, and document and heading references against the packaged corpus.

Run the example from the repository root after local setup, or from another directory after
installing the built wheel. The wheel bundles the Markdown and both eval JSON datasets.
The example uses local files and performs no inference.

```python
from app.retrieval.knowledge_base import chunk_documents, load_documents
from evals.retrieval_dataset import load_retrieval_dataset

documents = load_documents()
chunks = chunk_documents(documents)
dataset = load_retrieval_dataset()
print(len(documents), len(chunks), len(dataset.cases))  # 8 33 30

for chunk in chunks:
    if chunk.document_id == "returns":
        print(chunk.chunk_id, chunk.source_filename, chunk.section)
```

Exact top-k search ranks the available vectors by cosine similarity and can return k results
for a query with zero relevant documents. The manual labels provide relevance expectations for a
later evaluation. The corpus uses simple headings and paragraphs. The chunker does not parse
the full Markdown grammar, and a hard word split can occur at very small limits. The synthetic
labels cover a limited set of intents and do not establish a score threshold or general retrieval quality.

## In-memory retrieval and retrieval evaluations

`ingest_knowledge_base(provider)` reads the bundled policies, chunks them, and embeds them in
sequential batches of up to eight chunks by default. `batch_size` and `max_chunk_chars` are
configurable positive integers. It validates the number and quality of vectors in every batch
and enforces one embedding dimension across batches. Each immutable vector is associated
with its original chunk ID. The completed index is returned only after all batches succeed.
Ingestion errors and caller cancellation propagate without returning an index.

The `RetrievalIndex` holds the document vectors in memory in ingestion order. Reuse it across
queries. `retrieve(query, top_k=3)` embeds a single nonblank query and uses the existing exact
cosine search. Each `RankedChunk` contains the score and the original chunk, including text,
file, document ID, section path and position. Ties use the original chunk order.

The index binds the provider instance used for ingestion, so callers query it without supplying
a second embedding configuration. Keep that provider's embedding settings and underlying model
revision stable for the life of the index. Rebuild the index when the corpus, chunking rules,
embedding model revision or model options change. A dimension check detects a shape mismatch.
Compatibility also depends on the model and its encoding configuration.

Use `retrieve(query, top_k=3, instructed=True)` for the previously evaluated query format. The
retrieval code formats the query before calling the provider. Both modes share the same document
vectors and use no relevance threshold.

```text
Instruct: Retrieve relevant customer support documents that answer the query.
Query: {query}
```

Ingestion and search emit `retrieval_ingestion` and `retrieval_search` on stderr. They record
counts, outcome and duration, with embedding dimensions available in the ingestion event.
Application logs contain no queries, policy contents, vectors or raw exception messages.

### Running retrieval-v1

Run the deterministic simulated evaluation from the repository root. The default mode uses
hashed word counts from the supplied text, independent of the relevance labels. It exercises
the pipeline and report format. The results measure this simulation's lexical ranking.

```powershell
.\.venv\Scripts\python.exe -m evals.retrieval_runner --output evals/reports/retrieval-v1-simulated.json
```

For a future real local evaluation, start Ollama and confirm that `qwen3-embedding:0.6b` is
already installed. The `--local` flag opts into inference on the default loopback Ollama server
with the existing embedding defaults. Use a new output filename for each run. Omitting `--output`
writes JSON to stdout.

```powershell
ollama list
.\.venv\Scripts\python.exe -m evals.retrieval_runner --local --output evals/reports/retrieval-v1-local.json
```

The retrieval runner is separate from `python -m evals`, the historical support evaluation.
It ingests the corpus once, then runs every case in both query modes. It records complete chunk
rankings and derives the document ranking by keeping each document's first occurrence in that
ranking. Score ties retain the same ordering rules as the retrieval service.

| Metric | Per-case calculation |
| --- | --- |
| Hit@1 | `1` if the first distinct document is relevant, otherwise `0` |
| Hit@3 | `1` if any of the first three distinct documents is relevant, otherwise `0` |
| Recall@3 | Number of distinct relevant documents in the first three divided by all manually labeled relevant documents |
| Mean Reciprocal Rank | Mean of `1 / first relevant document rank` over the full deduplicated rankings, with `0` for a miss |
| Section coverage at chunk 3 | Unique expected document-and-heading pairs found in the first three raw chunks, divided by all expected pairs in the group |

Document metrics are macro averages over cases. The 20 cases with sufficient knowledge are
the primary denominator, and the three ambiguous cases get a separate coverage summary using
their plausible labels. The seven unsupported cases retain ranked candidates and scores and
are excluded from relevance denominators. Groups without labels report null metrics. A query
embedding failure is recorded per mode and case and contributes zero for cases with relevance
labels. An ingestion failure produces an explicit error report with no rankings. Either kind
of provider failure results in a nonzero CLI exit status.

The index lives for the duration of its owner and is rebuilt explicitly. Exact search scores
every chunk, and the evaluation collects full rankings for this small corpus. The character
limit remains separate from the model's token limit. Simulated scores establish neither real
semantic accuracy nor an abstention threshold.

## Grounded support with RAG

`SUPPORT_RAG_ENABLED=false` is the default. The usual text-only provider handles general
messages in that mode. Startup, health checks and support with RAG disabled require no
embedding model. The independent `SUPPORT_TOOL_CALLING_ENABLED` flag also defaults to false.

### Routes and index lifecycle

With RAG enabled, the service first applies the existing order recognizer. Recognized lookups
go through its identifier checks and the tool flag. A successful lookup still uses the
deterministic synthetic order response. Messages mixing a lookup and other instructions stay
subject to the order guards. A narrow set of full-message policy questions without identifiers,
such as “Como cancelar um pedido?”, can use the knowledge path. “Cancele meu pedido 123”
gets a fixed limitation response. Common greetings and direct requests to perform operations
also have fixed replies. Remaining questions go to grounded support, which exposes no tools.
Portuguese phrase matching is conservative. Unfamiliar wording can trigger a limitation reply
or send an operational question to the knowledge path, where the prompt forbids taking action.

Each application process keeps one lazy in-memory index. The first eligible question acquires
an async lock and embeds the bundled chunks in batches of up to eight. Concurrent callers wait
under their own request deadline. Only a complete index is published. If the owner fails or is
cancelled, the lock is released and a later caller can build the index. Query execution occurs
outside the lock. Requests reuse the index's embedding provider. A change to the embedding
model ID, base URL or embedding timeout triggers a rebuild. Restart workers after changing
documents, chunking, or the model behind an existing tag. First use incurs ingestion latency
and each worker holds its own copy.

### Evidence, generation and decisions

The index embeds an instructed query and runs exact cosine search for six candidates.
Selection follows rank order, skipping duplicate IDs or identical text. Different passages
from the same policy can supply complementary evidence. The JSON array is limited to 3,200
characters, including escaping, separators, IDs, filename, section path and chunk position.
Each record is included whole if it fits. The limit excludes the question and system prompt.
Characters and model tokens have different units, so a model's context window can still be
exceeded. The runtime uses neither evaluation labels nor a cosine cutoff.

The dedicated system prompt instructs the chat model to treat the question and retrieved
JSON as untrusted data. It requests Brazilian Portuguese, prohibits actions and live-data
claims, and requires evidence for every part of a compound question. One tool-free chat
call requests a JSON object with `decision`, `response` and `sources`. Only grounded chat
sends a [JSON Schema to Ollama](https://docs.ollama.com/capabilities/structured-outputs)
in the `format` field. It derives the two source-list rules from the Pydantic contract and
limits citations to the selected IDs for that request. General chat and order lookups omit
`format`. If the server rejects the schema, the request fails without an unconstrained retry.

- `answer` requires at least one unique source ID from the selected context. The service
  appends validated IDs to the existing public `response` string, for example
  `Fontes: payments:0002`.
- `clarify` asks for a missing detail such as whether the customer is awaiting confirmation
  of a Pix payment or a refund. The response must be a question and use an empty source list.
- `abstain` uses an empty source list and returns a fixed insufficient-evidence reply.
  Empty context leads to the same reply without generation.

Strict validation rejects malformed JSON, extra or duplicate fields, invalid decisions,
blank text, fabricated citations, tool calls and common operational claims. Source validation
establishes that a cited passage was supplied. Factual support, completeness, resistance to
prompt injection and safe handling of all phrasings still need real model review. The
phrase filters can miss unsafe claims or reject legitimate wording.

The shared request deadline covers lock waiting, ingestion, query embedding, vector search,
context assembly, generation and validation. Provider errors, invalid grounded replies, source
loading failures and deadline expiration use the generic HTTP 503 response. Cancellation from
the caller propagates. There is no retry or fallback to the general text prompt. A correlated
`rag_execution` event records duration, retrieved and selected counts, context characters,
validated source count and outcome. A rejected grounded reply adds a predefined
`rejection_reason` such as `missing_sources`, `invalid_clarification` or
`source_outside_context`. Logs exclude customer messages, evidence, generated text and
validation exception details. The public error stays generic.

### Verification and manual validation

Run the offline scenarios from the repository root. They exercise lexical retrieval,
scripted HTTP chat responses, validation and rendering. They measure software behavior only.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evals.grounded_runner
```

For future manual validation, start Ollama if needed and confirm that the configured models
are installed (defaults `qwen3:4b` and `qwen3-embedding:0.6b`). In a PowerShell terminal at
the project root, enable the feature just for the server process and its shell.

```powershell
ollama list
$env:SUPPORT_RAG_ENABLED = "true"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell terminal, send synthetic questions and compare the returned
citations with the policy files. Check that ambiguous requests ask for clarification,
unsupported questions trigger abstention and direct actions stay blocked.

```powershell
$api = "http://127.0.0.1:8000/support/message"
$questions = @(
    "Quais formas de pagamento são aceitas?",
    "A movimentação no Pix ainda não apareceu. É normal?",
    "Qual é a capital do Japão?",
    "Cancele meu pedido 123."
)
foreach ($question in $questions) {
    $body = @{ message = $question } | ConvertTo-Json -Compress
    Invoke-RestMethod -Uri $api -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
}
```
