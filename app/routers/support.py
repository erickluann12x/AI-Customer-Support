from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import get_support_service
from app.providers.llm_provider import LLMProviderError
from app.schemas.support import SupportRequest, SupportResponse, SupportUnavailableResponse
from app.services.support_service import SupportService
from app.services.tool_calling_orchestrator import ToolCallingError

router = APIRouter(prefix="/support", tags=["Support"])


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
def send_message(
    request: SupportRequest,
    support_service: Annotated[SupportService, Depends(get_support_service)],
) -> SupportResponse:
    try:
        response = support_service.process_message(request.message)
    except (LLMProviderError, ToolCallingError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="O atendimento está temporariamente indisponível. Tente novamente mais tarde.",
        ) from None
    return SupportResponse(response=response)
