import asyncio
import logging
from time import perf_counter
from uuid import uuid4

from fastapi.routing import APIRoute
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.observability import log_event, request_id_context

logger = logging.getLogger(__name__)

_KNOWN_METHODS = frozenset(
    {"CONNECT", "DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT", "TRACE"}
)


def _route_template(scope: Scope) -> str:
    route = scope.get("route")
    return route.path_format if isinstance(route, APIRoute) else "unresolved"


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = perf_counter()
        method = scope["method"] if scope["method"] in _KNOWN_METHODS else "OTHER"
        status_code: int | None = None
        request_id = uuid4().hex

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
                await send(message)
                status_code = message["status"]
            else:
                await send(message)

        def log_terminal_event(outcome: str | None = None) -> None:
            duration_ms = round((perf_counter() - started) * 1000, 3)
            common_fields = {
                "method": method,
                "route": _route_template(scope),
                "status_code": status_code,
                "duration_ms": duration_ms,
            }
            if outcome is None:
                log_event(logger, "request_completed", **common_fields)
            else:
                level = logging.ERROR if outcome == "unexpected_error" else logging.WARNING
                log_event(logger, "request_failed", level=level, outcome=outcome, **common_fields)

        token = request_id_context.set(request_id)
        try:
            log_event(logger, "request_started", method=method, route=_route_template(scope))
            await self.app(scope, receive, send_with_request_id)
        except asyncio.CancelledError:
            log_terminal_event("cancelled")
            raise
        except Exception:
            log_terminal_event("unexpected_error")
            raise
        else:
            if status_code is None:
                log_terminal_event("response_not_started")
            elif status_code >= 500:
                log_terminal_event("http_5xx")
            else:
                log_terminal_event()
        finally:
            request_id_context.reset(token)
