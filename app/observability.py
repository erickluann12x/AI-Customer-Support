import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from json import dumps
from math import isfinite
from threading import Lock

request_id_context: ContextVar[str | None] = ContextVar("request_id", default=None)

_APPLICATION_LOGGER_NAME = "app"
_HANDLER_NAME = "app.structured"
_CONFIGURATION_LOCK = Lock()
_EVENT_FIELDS = {
    "request_started": ("method", "route"),
    "request_completed": ("method", "route", "status_code", "duration_ms"),
    "request_failed": ("method", "route", "status_code", "duration_ms", "outcome"),
    "inference_attempt": (
        "provider", "model", "state", "outcome", "duration_ms", "http_duration_ms", "remaining_ms",
    ),
    "embedding_attempt": ("provider", "model", "outcome", "duration_ms", "batch_size"),
    "retrieval_ingestion": (
        "document_count", "chunk_count", "embedding_batch_count", "embedding_dimensions",
        "duration_ms", "outcome",
    ),
    "retrieval_search": ("requested_count", "returned_count", "duration_ms", "outcome"),
    "rag_execution": (
        "duration_ms", "retrieved_count", "selected_count", "context_chars", "source_count", "outcome",
    ),
    "tool_attempt": ("tool", "outcome", "duration_ms"),
    "agent_execution": (
        "chat_calls", "tool_attempts_charged", "tool_attempts_processed", "tool_attempts_blocked",
        "duration_ms", "outcome",
    ),
    "support_deadline_exceeded": (),
}
_OPTIONAL_EVENT_FIELDS = {
    "rag_execution": ("rejection_reason",),
    "embedding_attempt": ("embedding_dimensions", "input_tokens", "model_load_ms"),
    "inference_attempt": (
        "input_tokens", "output_tokens", "model_load_ms", "prompt_eval_ms", "generation_ms",
        "ollama_total_ms", "output_tokens_per_second", "done_reason",
    ),
}


class JsonEventFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds")
        event = {
            "timestamp": timestamp.replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.event,
            "request_id": record.request_id,
        }
        for field in (*_EVENT_FIELDS[record.event], *_OPTIONAL_EVENT_FIELDS.get(record.event, ())):
            if field in record.event_fields:
                value = record.event_fields[field]
                event[field] = None if isinstance(value, float) and not isfinite(value) else value
        return dumps(event, allow_nan=False, separators=(",", ":"))


def configure_application_logging() -> None:
    """Install the application's stderr handler once, without configuring the root logger."""
    with _CONFIGURATION_LOCK:
        logger = logging.getLogger(_APPLICATION_LOGGER_NAME)
        if any(handler.name == _HANDLER_NAME for handler in logger.handlers):
            return

        handler = logging.StreamHandler()
        handler.name = _HANDLER_NAME
        handler.setFormatter(JsonEventFormatter())
        handler.addFilter(lambda record: getattr(record, "event", None) in _EVENT_FIELDS)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: str | int | float | None,
) -> None:
    approved_fields = {field: fields[field] for field in _EVENT_FIELDS[event]}
    for field in _OPTIONAL_EVENT_FIELDS.get(event, ()):
        if field in fields:
            approved_fields[field] = fields[field]
    configure_application_logging()
    logger.log(
        level,
        event,
        extra={
            "event": event,
            "request_id": request_id_context.get(),
            "event_fields": approved_fields,
        },
    )
