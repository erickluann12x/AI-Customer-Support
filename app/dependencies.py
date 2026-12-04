from app.config import load_settings
from app.providers.ollama_provider import OllamaProvider
from app.services.support_service import SupportService


def get_support_service() -> SupportService:
    return SupportService(OllamaProvider(load_settings()))
