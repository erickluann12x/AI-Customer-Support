from typing import Protocol


class LLMProviderError(RuntimeError):
    """An expected failure while generating a response."""


class LLMProvider(Protocol):
    def generate_response(self, message: str) -> str: ...
