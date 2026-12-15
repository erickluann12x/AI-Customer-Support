from fastapi import FastAPI
from starlette.types import ASGIApp

from app.dependencies import ApplicationIndex
from app.request_logging import RequestLoggingMiddleware
from app.routers.support import router as support_router
from app.schemas.health import HealthResponse


class SupportApplication(FastAPI):
    def build_middleware_stack(self) -> ASGIApp:
        # Wrap ServerErrorMiddleware so its 500 response passes through the same ASGI send.
        return RequestLoggingMiddleware(super().build_middleware_stack())


app = SupportApplication(
    title="AI Customer Support",
    version="0.1.0",
    telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
)
app.state.knowledge_index = ApplicationIndex()
app.include_router(support_router)


@app.get("/health")
def health_check() -> HealthResponse:
    return HealthResponse(status="ok")
