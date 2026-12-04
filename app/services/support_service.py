from app.providers.llm_provider import LLMProvider


class SupportService:
    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    def process_message(self, message: str) -> str:
        return self._provider.generate_response(message)
