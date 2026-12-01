from fastapi import APIRouter, status

from app.schemas.support import SupportRequest, SupportResponse
from app.services.support_service import SupportService

router = APIRouter(prefix="/support", tags=["Support"])
support_service = SupportService()


@router.post("/message", response_model=SupportResponse, status_code=status.HTTP_200_OK)
def send_message(request: SupportRequest) -> SupportResponse:
    response = support_service.process_message(request.message)
    return SupportResponse(response=response)
