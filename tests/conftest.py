import json
import logging
from io import StringIO
from typing import Any

import pytest

from app.observability import JsonEventFormatter, configure_application_logging
from app.request_deadline import RequestDeadline


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def active_deadline() -> RequestDeadline:
    return RequestDeadline(expires_at=60.0, clock=lambda: 0.0)


class ApplicationLogs(StringIO):
    def events(self, name: str | None = None) -> list[dict[str, Any]]:
        events = [json.loads(line) for line in self.getvalue().splitlines()]
        return [event for event in events if name is None or event["event"] == name]


@pytest.fixture
def app_logs(monkeypatch: pytest.MonkeyPatch) -> ApplicationLogs:
    configure_application_logging()
    [handler] = [
        handler for handler in logging.getLogger("app").handlers
        if isinstance(handler.formatter, JsonEventFormatter)
    ]
    stream = ApplicationLogs()
    monkeypatch.setattr(handler, "stream", stream)
    return stream
