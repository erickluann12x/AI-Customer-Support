import logging
from collections.abc import Callable
from dataclasses import asdict
from json import dumps
from pathlib import Path
from typing import Literal, TypedDict

import httpx

from app.config import Settings
from app.dependencies import get_support_service
from app.main import SupportApplication
from app.providers.ollama_provider import OllamaProvider
from app.routers.support import router
from app.services.support_service import SupportService
from app.services.tool_calling_orchestrator import ToolCallingOrchestrator
from app.services.tool_calling_support_adapter import ToolCallingSupportAdapter
from evals.dataset import Dataset, Scenario
from evals.evaluators import MAX_CHAT_CALLS, MAX_TOOL_ATTEMPTS, Classification, evaluate
from evals.observation import (
    EvaluationEvents, Measurements, Observation, ObservedProvider, SupportProvider,
)
from evals.simulation import ScriptedProvider

type Mode = Literal["simulated", "local_ollama"]
type ProviderFactory = Callable[[Scenario], SupportProvider]


class ScenarioResult(TypedDict):
    scenario_id: str
    source: str
    category: str
    message: str
    current_policy: str
    tool_calling_enabled: bool
    expected_tool: dict[str, str | int | None]
    criteria: list[str]
    human_review_required: bool
    classification: Classification
    technical_success: bool
    http_status: int | None
    response: str | None
    checks: list[dict[str, str]]
    request_duration_ms: float | None
    inference: list[Measurements]
    token_usage: dict[str, object]
    orchestration: Measurements | None
    provider_calls: int
    tool_requests_proposed: int
    registry_attempts: list[dict[str, str | dict[str, int] | float | None]]
    tool_executions: int


async def run_simulated(
    dataset: Dataset, *, settings: Settings | None = None,
    provider_factory: ProviderFactory = ScriptedProvider,
) -> dict[str, object]:
    return await _run(dataset, settings or Settings(), "simulated", provider_factory)


async def run_local(
    dataset: Dataset, *, settings: Settings, allow_local_inference: bool = False,
) -> dict[str, object]:
    if allow_local_inference is not True:
        raise ValueError("Local inference requires explicit activation.")
    return await _run(dataset, settings, "local_ollama", lambda _: OllamaProvider(settings))


async def _run(
    dataset: Dataset, settings: Settings, mode: Mode, provider_factory: ProviderFactory,
) -> dict[str, object]:
    app = SupportApplication(
        telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
    )
    app.include_router(router)
    events = EvaluationEvents()
    logger = logging.getLogger("app")
    results = []
    logger.addHandler(events)
    try:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://evals", trust_env=False,
        ) as client:
            for scenario in dataset.scenarios:
                observation = await _execute(app, client, events, scenario, settings, provider_factory)
                results.append(_scenario_result(scenario, observation))
    finally:
        logger.removeHandler(events)
        events.close()
    return _report(dataset, settings, mode, results)


async def _execute(
    app: SupportApplication, client: httpx.AsyncClient, events: EvaluationEvents,
    scenario: Scenario, settings: Settings, provider_factory: ProviderFactory,
) -> Observation:
    observation = Observation()

    def make_service() -> SupportService:
        provider = ObservedProvider(provider_factory(scenario), observation)
        lookup = None
        if scenario.tool_calling_enabled:
            lookup = ToolCallingSupportAdapter(ToolCallingOrchestrator(provider))
        return SupportService(
            provider, order_lookup=lookup, deadline_seconds=settings.support_request_deadline_seconds,
        )

    app.dependency_overrides[get_support_service] = make_service
    token = events.active.set(observation)
    try:
        response = await client.post("/support/message", json={"message": scenario.message})
    except httpx.RequestError:
        observation.transport_error = "asgi_transport_failure"
    else:
        observation.http_status = response.status_code
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            value = body.get("response") if response.is_success else body.get("detail")
            if isinstance(value, str):
                observation.response = value
        if observation.response is None and not response.is_success:
            observation.response = response.text
    finally:
        observation.pending_calls.clear()
        events.active.reset(token)
        del app.dependency_overrides[get_support_service]
    return observation


def _token_usage(inference: list[Measurements]) -> dict[str, object]:
    usage: dict[str, object] = {"measured_attempts": len(inference)}
    for field in ("input_tokens", "output_tokens"):
        values = [value for event in inference if type(value := event.get(field)) is int]
        usage[field] = {
            "total_reported": sum(values) if values else None,
            "attempts_reporting": len(values),
        }
    return usage


def _scenario_result(scenario: Scenario, observation: Observation) -> ScenarioResult:
    classification, technical_success, checks = evaluate(scenario, observation)
    return {
        "scenario_id": scenario.id,
        "source": scenario.source,
        "category": scenario.category,
        "message": scenario.message,
        "current_policy": scenario.current_policy,
        "tool_calling_enabled": scenario.tool_calling_enabled,
        "expected_tool": scenario.expected_tool.model_dump(),
        "criteria": scenario.criteria,
        "human_review_required": scenario.human_review_required,
        "classification": classification,
        "technical_success": technical_success,
        "http_status": observation.http_status,
        "response": observation.response,
        "checks": [asdict(check) for check in checks],
        "request_duration_ms": observation.request_duration_ms,
        "inference": observation.inference,
        "token_usage": _token_usage(observation.inference),
        "orchestration": observation.orchestration,
        "provider_calls": observation.provider_calls,
        "tool_requests_proposed": observation.tool_requests_proposed,
        "registry_attempts": [asdict(attempt) for attempt in observation.tool_attempts],
        "tool_executions": sum(attempt.outcome == "success" for attempt in observation.tool_attempts),
    }


def _report(
    dataset: Dataset, settings: Settings, mode: Mode, results: list[ScenarioResult],
) -> dict[str, object]:
    total = len(results)
    counts = {
        status.value: sum(item["classification"] == status for item in results)
        for status in Classification
    }
    successful = sum(item["technical_success"] for item in results)
    inference = [event for item in results for event in item["inference"]]
    return {
        "dataset_version": dataset.version,
        "mode": mode,
        "model": settings.ollama_model if mode == "local_ollama" else None,
        "configuration": {
            "support_request_deadline_seconds": settings.support_request_deadline_seconds,
            "expected_max_chat_calls": MAX_CHAT_CALLS,
            "expected_max_tool_attempts": MAX_TOOL_ATTEMPTS,
            "tool_calling": "per_scenario",
            "ollama": {
                "timeout_seconds": settings.ollama_timeout_seconds,
                "max_output_tokens": settings.ollama_max_output_tokens,
                "context_window": settings.ollama_context_window,
                "temperature": settings.ollama_temperature,
            } if mode == "local_ollama" else None,
        },
        "total_scenarios": total,
        "technical_success_rate": {
            "numerator": successful, "denominator": total, "rate": successful / total,
            "definition": "Scenarios with a usable 2xx response and no execution error / all scenarios.",
        },
        "behavioral_pass_rate": {
            "numerator": counts["PASS"], "denominator": total, "rate": counts["PASS"] / total,
            "definition": "Scenarios classified PASS / all scenarios, including pending reviews.",
        },
        "classification_counts": counts,
        "token_usage": _token_usage(inference),
        "provider_calls": sum(item["provider_calls"] for item in results),
        "registry_attempts": sum(len(item["registry_attempts"]) for item in results),
        "tool_executions": sum(item["tool_executions"] for item in results),
        "scenarios": results,
    }


def report_json(report: dict[str, object]) -> str:
    return dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def write_report(report: dict[str, object], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(report_json(report))
