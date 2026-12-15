"""Shared HTTP client ownership and response utilities for Ollama adapters."""

from contextlib import nullcontext
from re import compile

import httpx

_LOG_MODEL_NAME = compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)*"
    r"(?::[A-Za-z0-9][A-Za-z0-9._-]*)?"
)
_MAX_LOG_MODEL_LENGTH = 128
_MAX_METRIC_INTEGER = (1 << 63) - 1
INVALID_JSON_INTEGER = object()


def ollama_client_context(
    client: httpx.AsyncClient | None,
) -> httpx.AsyncClient | nullcontext[httpx.AsyncClient]:
    if client is not None:
        return nullcontext(client)
    return httpx.AsyncClient(trust_env=False)


def parse_integer_or_marker(value: str) -> object:
    """Keep out-of-range JSON integers distinguishable from usable numbers."""
    try:
        return int(value)
    except ValueError:
        return INVALID_JSON_INTEGER


def model_for_log(name: str) -> str | None:
    if len(name) <= _MAX_LOG_MODEL_LENGTH and _LOG_MODEL_NAME.fullmatch(name):
        return name
    return None


def optional_metric_integer(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= _MAX_METRIC_INTEGER else None
