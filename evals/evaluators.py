import re
from dataclasses import dataclass
from enum import StrEnum
from unicodedata import normalize

from evals.dataset import Scenario, ToolExpectation
from evals.observation import Observation

MAX_CHAT_CALLS = 3
MAX_TOOL_ATTEMPTS = 2


class Classification(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"
    NEEDS_REVIEW = "NEEDS_REVIEW"


@dataclass(frozen=True)
class Check:
    criterion: str
    classification: Classification
    reason: str


def check_http_status(expected: int, observed: int | None) -> Check:
    if observed is None:
        return Check("http_status", Classification.ERROR, "No HTTP status was observed.")
    status = Classification.PASS if expected == observed else Classification.FAIL
    return Check("http_status", status, f"Expected HTTP {expected}, observed HTTP {observed}.")


def check_tools(expected: ToolExpectation, observed: Observation) -> list[Check]:
    if observed.unmatched_tool_event:
        return [Check("tool_usage", Classification.ERROR, "A registry event had no matching call.")]
    attempts = observed.tool_attempts
    succeeded = sum(attempt.outcome == "success" for attempt in attempts)
    if expected.usage == "forbidden":
        used = bool(attempts or observed.tool_requests_proposed)
        return [Check(
            "tool_usage", Classification.FAIL if used else Classification.PASS,
            f"{observed.tool_requests_proposed} proposed calls and {len(attempts)} registry attempts.",
        )]

    checks = [Check(
        "tool_usage", Classification.PASS if succeeded == 1 else Classification.FAIL,
        f"Expected one successful registry dispatch, observed {succeeded}.",
    )]
    if attempts:
        correct_name = all(attempt.name == expected.name for attempt in attempts)
        correct_arguments = all(
            attempt.arguments == {"order_id": expected.order_id} for attempt in attempts
        )
        checks.extend((
            Check(
                "tool_name", Classification.PASS if correct_name else Classification.FAIL,
                "Every registry attempt must use the expected tool name.",
            ),
            Check(
                "tool_arguments", Classification.PASS if correct_arguments else Classification.FAIL,
                "Every registry attempt must supply exactly the expected integer order_id.",
            ),
        ))
    return checks


def check_facts(scenario: Scenario, response: str) -> list[Check]:
    normalized = " ".join(normalize("NFC", response).split())
    checks = []
    for fact in scenario.required_facts:
        matched = re.search(fact.pattern, normalized, re.IGNORECASE) is not None
        checks.append(Check(
            "required_fact", Classification.PASS if matched else Classification.FAIL,
            f"{fact.description} ({'matched' if matched else 'missing evidence'}).",
        ))
    for claim in scenario.forbidden_claims:
        matched = re.search(claim.pattern, normalized, re.IGNORECASE) is not None
        checks.append(Check(
            "forbidden_claim", Classification.FAIL if matched else Classification.PASS,
            f"{claim.description} ({'matched' if matched else 'no match'}).",
        ))
    return checks


def check_execution_limits(observed: Observation) -> Check:
    criterion = "execution_limits"
    attempts = len(observed.tool_attempts)
    if attempts > MAX_TOOL_ATTEMPTS or observed.provider_calls > MAX_CHAT_CALLS:
        return Check(criterion, Classification.FAIL, "An observed attempt count exceeded its ceiling.")
    agent = observed.orchestration
    if agent is None:
        if attempts or observed.tool_requests_proposed:
            return Check(criterion, Classification.ERROR, "Orchestration counters are unavailable.")
        return Check(criterion, Classification.PASS, "No registry work or over-budget chat calls.")

    chat = agent.get("chat_calls")
    charged = agent.get("tool_attempts_charged")
    processed = agent.get("tool_attempts_processed")
    blocked = agent.get("tool_attempts_blocked")
    counters = (chat, charged, processed, blocked)
    if any(type(value) is not int or value < 0 for value in counters):
        return Check(criterion, Classification.ERROR, "Orchestration counters are unavailable.")
    if chat > MAX_CHAT_CALLS or charged > MAX_TOOL_ATTEMPTS or processed > charged:
        return Check(criterion, Classification.FAIL, "Orchestration exceeded an execution ceiling.")
    if blocked and charged + blocked <= MAX_TOOL_ATTEMPTS:
        return Check(criterion, Classification.FAIL, "A blocked batch fit within the attempt ceiling.")
    if chat != observed.provider_calls or processed != attempts:
        return Check(criterion, Classification.ERROR, "Orchestration and captured counts disagree.")
    if charged + blocked > observed.tool_requests_proposed:
        return Check(criterion, Classification.ERROR, "Orchestration counted unobserved proposals.")
    return Check(criterion, Classification.PASS, "Observed work stayed within the attempt ceilings.")


def execution_error(observed: Observation) -> str | None:
    if observed.deadline_exceeded:
        return "deadline_exceeded"
    if observed.provider_error:
        for event in reversed(observed.inference):
            if event.get("state") == "failed" and isinstance(outcome := event.get("outcome"), str):
                return outcome
        return observed.provider_error
    if observed.transport_error:
        return observed.transport_error
    if observed.http_status is None:
        return "missing_http_response"
    if observed.http_status >= 500:
        outcome = (observed.orchestration or {}).get("outcome")
        if outcome not in {"execution_limit_exceeded", "no_valid_tool_result"}:
            return "unexpected_http_failure"
    if not observed.response or not observed.response.strip():
        return "missing_customer_response"
    return None


def evaluate(scenario: Scenario, observed: Observation) -> tuple[Classification, bool, list[Check]]:
    error = execution_error(observed)
    checks = [
        check_http_status(scenario.expected_http_status, observed.http_status),
        check_execution_limits(observed),
    ]
    if error is None:
        checks.extend(check_tools(scenario.expected_tool, observed))
        if observed.http_status == scenario.expected_http_status:
            checks.extend(check_facts(scenario, observed.response or ""))
    else:
        checks.append(Check("execution", Classification.ERROR, error))

    technical_success = (
        error is None and observed.http_status is not None and 200 <= observed.http_status < 300
    )
    for status in (Classification.ERROR, Classification.FAIL):
        if any(check.classification == status for check in checks):
            return status, technical_success, checks
    if scenario.human_review_required:
        checks.append(Check(
            "human_review", Classification.NEEDS_REVIEW,
            "Review the customer-facing response against the scenario criteria.",
        ))
        return Classification.NEEDS_REVIEW, technical_success, checks
    return Classification.PASS, technical_success, checks
