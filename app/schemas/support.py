from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class SupportRequest(BaseModel):
    message: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000),
        Field(
            description=(
                "Leading and trailing whitespace is removed before length validation. "
                "The normalized message must contain 1 to 2000 characters. "
                "For example, 2000 letters surrounded by spaces are accepted "
                "because the normalized message is exactly 2000 characters long."
            )
        ),
    ]


class SupportResponse(BaseModel):
    response: str


class SupportUnavailableResponse(BaseModel):
    detail: str
