from ipaddress import ip_address
from os import environ
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator

from app.request_deadline import DEFAULT_SUPPORT_REQUEST_DEADLINE_SECONDS


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    openai_api_key: SecretStr | None = None
    openai_model: str = Field(default="gpt-5.4-mini", min_length=1)
    openai_max_output_tokens: int = Field(default=300, gt=0)
    openai_timeout_seconds: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    openai_max_retries: int = Field(default=0, ge=0)

    ollama_base_url: HttpUrl = Field(default="http://127.0.0.1:11434", validate_default=True)
    ollama_model: str = Field(default="qwen3:4b", min_length=1, pattern=r"^\S+$")
    ollama_timeout_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    ollama_max_output_tokens: int = Field(default=300, gt=0)
    ollama_context_window: int = Field(default=4096, gt=0)
    ollama_temperature: float = Field(default=0.3, ge=0, allow_inf_nan=False)
    ollama_embedding_model: str = Field(
        default="qwen3-embedding:0.6b", min_length=1, pattern=r"^\S+$"
    )
    ollama_embedding_timeout_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)

    support_tool_calling_enabled: bool = False
    support_rag_enabled: bool = False
    support_request_deadline_seconds: float = Field(
        default=DEFAULT_SUPPORT_REQUEST_DEADLINE_SECONDS, gt=0, allow_inf_nan=False
    )

    @field_validator("support_request_deadline_seconds", mode="before")
    @classmethod
    def reject_boolean_deadline(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Support deadline must be a positive number of seconds.")
        return value

    @field_validator("ollama_embedding_timeout_seconds", mode="before")
    @classmethod
    def reject_boolean_embedding_timeout(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Ollama embedding timeout must be a positive number of seconds.")
        return value

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_base_url(cls, value: HttpUrl) -> HttpUrl:
        if any(
            part is not None for part in (value.username, value.password, value.query, value.fragment)
        ):
            raise ValueError("Ollama base URL must not include credentials, a query, or a fragment.")

        host = value.host or ""
        if host == "localhost":
            return value
        try:
            if ip_address(host.strip("[]")).is_loopback:
                return value
        except ValueError:
            pass
        raise ValueError("Ollama base URL must use a loopback host.")


def load_settings(env_file: Path = Path(".env")) -> Settings:
    """Load settings, giving process variables precedence over the local file."""
    file_values = dotenv_values(env_file, interpolate=False)
    values: dict[str, str] = {}
    for field_name in Settings.model_fields:
        env_name = field_name.upper()
        value = environ.get(env_name, file_values.get(env_name))
        if value is not None:
            values[field_name] = value

    if values.get("openai_api_key") == "":
        del values["openai_api_key"]

    return Settings.model_validate(values)
