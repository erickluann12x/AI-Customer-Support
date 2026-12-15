import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_support_service
from app.observability import log_event
from app.providers.embedding_provider import EmbeddingProviderError
from app.providers.llm_provider import LLMProviderError
from app.request_deadline import SupportDeadlineExceededError, support_deadline
from app.schemas.support import SupportRequest, SupportResponse, SupportUnavailableResponse
from app.services.grounded_support import GroundedResponseError, KnowledgeUnavailableError
from app.services.support_service import SupportService
from app.services.tool_calling_orchestrator import ToolCallingError

router = APIRouter(prefix="/support", tags=["Support"])
logger = logging.getLogger(__name__)


@router.post(
    "/message",
    response_model=SupportResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": SupportUnavailableResponse,
            "description": "O atendimento está temporariamente indisponível.",
        }
    },
)
async def send_message(
    request: SupportRequest,
    support_service: Annotated[SupportService, Depends(get_support_service)],
) -> SupportResponse:
    try:
        async with support_deadline(support_service.deadline_seconds) as deadline:
            response = await support_service.process_message(request.message, deadline=deadline)
            deadline.check()
            return SupportResponse(response=response)
    except (
        LLMProviderError, ToolCallingError, SupportDeadlineExceededError, EmbeddingProviderError,
        GroundedResponseError, KnowledgeUnavailableError,
    ) as exc:
        if isinstance(exc, SupportDeadlineExceededError):
            log_event(logger, "support_deadline_exceeded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="O atendimento está temporariamente indisponível. Tente novamente mais tarde.",
        ) from None
