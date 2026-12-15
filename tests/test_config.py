from os import environ
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, load_settings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_MAX_OUTPUT_TOKENS",
        "OPENAI_TIMEOUT_SECONDS",
        "OPENAI_MAX_RETRIES",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "OLLAMA_TIMEOUT_SECONDS",
        "OLLAMA_MAX_OUTPUT_TOKENS",
        "OLLAMA_CONTEXT_WINDOW",
        "OLLAMA_TEMPERATURE",
        "OLLAMA_EMBEDDING_MODEL",
        "OLLAMA_EMBEDDING_TIMEOUT_SECONDS",
        "SUPPORT_TOOL_CALLING_ENABLED",
        "SUPPORT_RAG_ENABLED",
        "SUPPORT_REQUEST_DEADLINE_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_load_settings_uses_safe_defaults() -> None:
    settings = load_settings()

    assert settings.openai_api_key is None
    assert settings.openai_model == "gpt-5.4-mini"
    assert settings.openai_max_output_tokens == 300
    assert settings.openai_timeout_seconds == 15
    assert settings.openai_max_retries == 0


def test_load_settings_uses_ollama_defaults() -> None:
    settings = load_settings()

    assert str(settings.ollama_base_url) == "http://127.0.0.1:11434/"
    assert settings.ollama_model == "qwen3:4b"
    assert settings.ollama_timeout_seconds == 60
    assert settings.ollama_max_output_tokens == 300
    assert settings.ollama_context_window == 4096
    assert settings.ollama_temperature == 0.3


def test_load_settings_uses_embedding_defaults() -> None:
    settings = load_settings()

    assert settings.ollama_embedding_model == "qwen3-embedding:0.6b"
    assert settings.ollama_embedding_timeout_seconds == 60


def test_load_settings_embedding_uses_process_override(monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = Path("settings.env")
    env_file.write_text(
        "OLLAMA_EMBEDDING_MODEL=file/embed:tag\nOLLAMA_EMBEDDING_TIMEOUT_SECONDS=15\n",
        encoding="utf-8",
    )
    assert load_settings(env_file).ollama_embedding_model == "file/embed:tag"
    assert load_settings(env_file).ollama_embedding_timeout_seconds == 15

    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "process/embed:tag")
    monkeypatch.setenv("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "0.25")

    settings = load_settings(env_file)
    assert settings.ollama_embedding_model == "process/embed:tag"
    assert settings.ollama_embedding_timeout_seconds == 0.25
    assert settings.ollama_model == "qwen3:4b"
    assert settings.ollama_timeout_seconds == 60


def test_settings_rejects_boolean_embedding_timeout() -> None:
    with pytest.raises(ValidationError, match="ollama_embedding_timeout_seconds"):
        Settings(ollama_embedding_timeout_seconds=True)


def test_load_settings_disables_tool_calling_by_default() -> None:
    assert load_settings().support_tool_calling_enabled is False


def test_rag_is_opt_in_and_independent_of_tool_calling(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_settings().support_rag_enabled is False
    env_file = Path("settings.env")
    env_file.write_text("SUPPORT_RAG_ENABLED=true\n", encoding="utf-8")
    settings = load_settings(env_file)
    assert settings.support_rag_enabled is True
    assert settings.support_tool_calling_enabled is False
    monkeypatch.setenv("SUPPORT_RAG_ENABLED", "0")
    assert load_settings(env_file).support_rag_enabled is False


def test_load_settings_uses_default_support_deadline() -> None:
    assert load_settings().support_request_deadline_seconds == 60


def test_settings_rejects_boolean_support_deadline() -> None:
    with pytest.raises(ValidationError, match="support_request_deadline_seconds"):
        Settings(support_request_deadline_seconds=True)


def test_load_settings_support_deadline_uses_process_override(monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = Path("settings.env")
    env_file.write_text("SUPPORT_REQUEST_DEADLINE_SECONDS=15\n", encoding="utf-8")

    assert load_settings(env_file).support_request_deadline_seconds == 15

    monkeypatch.setenv("SUPPORT_REQUEST_DEADLINE_SECONDS", "0.25")
    assert load_settings(env_file).support_request_deadline_seconds == 0.25


@pytest.mark.parametrize(
    ("value", "expected"), [("true", True), ("false", False), ("1", True), ("0", False)]
)
def test_load_settings_parses_tool_calling_flag(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv("SUPPORT_TOOL_CALLING_ENABLED", value)

    assert load_settings().support_tool_calling_enabled is expected


def test_tool_calling_flag_uses_process_override(monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = Path("settings.env")
    env_file.write_text("SUPPORT_TOOL_CALLING_ENABLED=true\n", encoding="utf-8")

    assert load_settings(env_file).support_tool_calling_enabled is True

    monkeypatch.setenv("SUPPORT_TOOL_CALLING_ENABLED", "false")

    assert load_settings(env_file).support_tool_calling_enabled is False


def test_load_settings_overrides_ollama_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text("OLLAMA_MODEL=file-model\n", encoding="utf-8")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://[::1]:12345")
    monkeypatch.setenv("OLLAMA_MODEL", "custom:tag")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("OLLAMA_MAX_OUTPUT_TOKENS", "100")
    monkeypatch.setenv("OLLAMA_CONTEXT_WINDOW", "2048")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0")

    settings = load_settings()

    assert str(settings.ollama_base_url) == "http://[::1]:12345/"
    assert settings.ollama_model == "custom:tag"
    assert settings.ollama_timeout_seconds == 12.5
    assert settings.ollama_max_output_tokens == 100
    assert settings.ollama_context_window == 2048
    assert settings.ollama_temperature == 0


def test_environment_overrides_local_file(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text(
        "OPENAI_API_KEY=local-fixture\n"
        "OPENAI_MODEL=local-model\n"
        "OPENAI_MAX_OUTPUT_TOKENS=100\n"
        "OPENAI_TIMEOUT_SECONDS=10\n"
        "OPENAI_MAX_RETRIES=1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "process-fixture")
    monkeypatch.setenv("OPENAI_MODEL", "process-model")
    monkeypatch.setenv("OPENAI_MAX_OUTPUT_TOKENS", "150")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "2")

    settings = load_settings()

    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "process-fixture"
    assert "process-fixture" not in repr(settings)
    assert settings.openai_model == "process-model"
    assert settings.openai_max_output_tokens == 150
    assert settings.openai_timeout_seconds == 2.5
    assert settings.openai_max_retries == 2


def test_load_settings_reads_local_file_without_exporting_values() -> None:
    env_file = Path("settings.env")
    env_file.write_text(
        "OPENAI_API_KEY=\nOPENAI_MODEL=local-model\nOPENAI_MAX_OUTPUT_TOKENS=200\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file)

    assert settings.openai_api_key is None
    assert settings.openai_model == "local-model"
    assert settings.openai_max_output_tokens == 200
    assert "OPENAI_MODEL" not in environ
    assert "OPENAI_MAX_OUTPUT_TOKENS" not in environ


@pytest.mark.parametrize(
    ("env_name", "value"),
    [
        ("OPENAI_MAX_OUTPUT_TOKENS", "0"),
        ("OPENAI_TIMEOUT_SECONDS", "inf"),
        ("OPENAI_MAX_RETRIES", "-1"),
        ("OLLAMA_BASE_URL", "ftp://localhost:11434"),
        ("OLLAMA_BASE_URL", "http://example.invalid"),
        ("OLLAMA_BASE_URL", "http://test:fixture@localhost:11434"),
        ("OLLAMA_BASE_URL", "http://localhost:11434?test=fixture"),
        ("OLLAMA_BASE_URL", "http://localhost:11434#example"),
        ("OLLAMA_MODEL", " "),
        ("OLLAMA_TIMEOUT_SECONDS", "0"),
        ("OLLAMA_MAX_OUTPUT_TOKENS", "-1"),
        ("OLLAMA_CONTEXT_WINDOW", "0"),
        ("OLLAMA_TEMPERATURE", "nan"),
        ("OLLAMA_TEMPERATURE", "-0.5"),
        ("OLLAMA_EMBEDDING_MODEL", ""),
        ("OLLAMA_EMBEDDING_MODEL", "model with spaces"),
        ("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "0"),
        ("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "-1"),
        ("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "inf"),
        ("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "nan"),
        ("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "true"),
        ("SUPPORT_TOOL_CALLING_ENABLED", "maybe"),
        ("SUPPORT_RAG_ENABLED", "maybe"),
        ("SUPPORT_RAG_ENABLED", ""),
        ("SUPPORT_TOOL_CALLING_ENABLED", ""),
        ("SUPPORT_REQUEST_DEADLINE_SECONDS", "0"),
        ("SUPPORT_REQUEST_DEADLINE_SECONDS", "-10"),
        ("SUPPORT_REQUEST_DEADLINE_SECONDS", "nan"),
        ("SUPPORT_REQUEST_DEADLINE_SECONDS", "inf"),
        ("SUPPORT_REQUEST_DEADLINE_SECONDS", "-inf"),
        ("SUPPORT_REQUEST_DEADLINE_SECONDS", ""),
        ("SUPPORT_REQUEST_DEADLINE_SECONDS", "true"),
    ],
)
def test_load_settings_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, env_name: str, value: str
) -> None:
    monkeypatch.setenv(env_name, value)

    with pytest.raises(ValidationError, match=env_name.lower()):
        load_settings()
