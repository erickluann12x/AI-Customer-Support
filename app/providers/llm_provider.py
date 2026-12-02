from typing import Protocol


class LLMProvider(Protocol):
    def generate_response(self, message: str) -> str: ...
