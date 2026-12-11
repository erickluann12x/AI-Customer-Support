from app.config import load_settings
from app.providers.ollama_provider import OllamaProvider
from app.services.support_service import SupportService
from app.services.tool_calling_orchestrator import ToolCallingOrchestrator
from app.services.tool_calling_support_adapter import ToolCallingSupportAdapter


def get_support_service() -> SupportService:
    settings = load_settings()
    provider = OllamaProvider(settings)
    if settings.support_tool_calling_enabled:
        orchestrator = ToolCallingOrchestrator(provider)
        order_lookup = ToolCallingSupportAdapter(orchestrator)
    else:
        order_lookup = None
    return SupportService(
        provider,
        order_lookup=order_lookup,
        deadline_seconds=settings.support_request_deadline_seconds,
    )
