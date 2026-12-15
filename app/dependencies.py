import asyncio
from functools import partial

from fastapi import Request

from app.config import Settings, load_settings
from app.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from app.providers.ollama_provider import OllamaProvider
from app.request_deadline import RequestDeadline
from app.retrieval.pipeline import RetrievalIndex, ingest_knowledge_base
from app.services.grounded_support import GroundedSupport, KnowledgeUnavailableError
from app.services.support_service import SupportService
from app.services.tool_calling_orchestrator import ToolCallingOrchestrator
from app.services.tool_calling_support_adapter import ToolCallingSupportAdapter


class ApplicationIndex:
    """One lazy, completed index per application and active embedding configuration."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._index: RetrievalIndex | None = None
        self._configuration: tuple[str, str, float] | None = None

    async def get(self, settings: Settings, deadline: RequestDeadline) -> RetrievalIndex:
        configuration = (
            str(settings.ollama_base_url), settings.ollama_embedding_model,
            settings.ollama_embedding_timeout_seconds,
        )
        async with self._lock:
            deadline.check()
            if self._index is not None and self._configuration == configuration:
                return self._index
            # Keep only the embedding configuration in the long-lived index.
            provider = OllamaEmbeddingProvider(Settings(
                ollama_base_url=settings.ollama_base_url,
                ollama_embedding_model=settings.ollama_embedding_model,
                ollama_embedding_timeout_seconds=settings.ollama_embedding_timeout_seconds,
            ))
            try:
                index = await ingest_knowledge_base(provider, deadline=deadline)
            except (OSError, ValueError):
                raise KnowledgeUnavailableError("Could not load the local knowledge base.") from None
            deadline.check()
            self._configuration = configuration
            self._index = index
            return index


def get_support_service(request: Request = None) -> SupportService:
    settings = load_settings()
    provider = OllamaProvider(settings)
    if settings.support_tool_calling_enabled:
        orchestrator = ToolCallingOrchestrator(provider)
        order_lookup = ToolCallingSupportAdapter(orchestrator)
    else:
        order_lookup = None
    grounded = None
    if settings.support_rag_enabled:
        index = request.app.state.knowledge_index if request is not None else ApplicationIndex()
        grounded = GroundedSupport(provider, partial(index.get, settings))
    return SupportService(
        provider,
        order_lookup=order_lookup,
        grounded=grounded,
        deadline_seconds=settings.support_request_deadline_seconds,
    )
