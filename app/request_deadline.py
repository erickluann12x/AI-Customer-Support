import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

DEFAULT_SUPPORT_REQUEST_DEADLINE_SECONDS = 60.0


class SupportDeadlineExceededError(RuntimeError):
    """Support processing exceeded its shared execution budget."""


@dataclass(frozen=True)
class RequestDeadline:
    expires_at: float
    clock: Callable[[], float]

    def remaining_seconds(self) -> float:
        return max(0.0, self.expires_at - self.clock())

    def check(self) -> None:
        if self.remaining_seconds() == 0:
            raise SupportDeadlineExceededError("The support request deadline expired.")


@asynccontextmanager
async def support_deadline(seconds: float) -> AsyncIterator[RequestDeadline]:
    clock = asyncio.get_running_loop().time
    deadline = RequestDeadline(clock() + seconds, clock)
    timeout = asyncio.timeout_at(deadline.expires_at)
    try:
        async with timeout:
            deadline.check()
            yield deadline
            deadline.check()
    except TimeoutError as exc:
        if timeout.expired() and isinstance(exc.__cause__, asyncio.CancelledError):
            raise SupportDeadlineExceededError("The support request deadline expired.") from None
        raise
