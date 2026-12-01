from fastapi import FastAPI

from app.routers.support import router as support_router
from app.schemas.health import HealthResponse

app = FastAPI(title="AI Customer Support", version="0.1.0")
app.include_router(support_router)


@app.get("/health")
def health_check() -> HealthResponse:
    return HealthResponse(status="ok")
