import pytest
from pydantic import ValidationError

from app.schemas.support import SupportRequest, SupportResponse


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        pytest.param("Help with my order", "Help with my order", id="valid"),
        pytest.param(" \tHelp with my order\n ", "Help with my order", id="trimmed"),
        pytest.param(" x ", "x", id="minimum-length-after-trim"),
        pytest.param(" " + "x" * 2000 + " ", "x" * 2000, id="maximum-length-after-trim"),
    ],
)
def test_support_request_accepts_valid_message(message: str, expected: str) -> None:
    request = SupportRequest(message=message)

    assert request.message == expected


@pytest.mark.parametrize(
    ("data", "error_type"),
    [
        pytest.param({"message": ""}, "string_too_short", id="empty"),
        pytest.param({"message": " \t\n "}, "string_too_short", id="whitespace-only"),
        pytest.param({}, "missing", id="missing"),
        pytest.param({"message": None}, "string_type", id="null"),
        pytest.param({"message": 123}, "string_type", id="integer"),
        pytest.param({"message": b"Help"}, "string_type", id="bytes"),
        pytest.param({"message": " " + "x" * 2001 + " "}, "string_too_long", id="too-long"),
    ],
)
def test_support_request_rejects_invalid_message(
    data: dict[str, object], error_type: str
) -> None:
    with pytest.raises(ValidationError) as error:
        SupportRequest.model_validate(data)

    validation_error, = error.value.errors()
    assert validation_error["loc"] == ("message",)
    assert validation_error["type"] == error_type


def test_support_response_serializes_valid_response() -> None:
    response = SupportResponse(response="How can I help?")

    assert response.model_dump(mode="json") == {"response": "How can I help?"}
