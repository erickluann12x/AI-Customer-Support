import pytest

from app.request_deadline import RequestDeadline


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def active_deadline() -> RequestDeadline:
    return RequestDeadline(expires_at=60.0, clock=lambda: 0.0)
