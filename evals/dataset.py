import re
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

DEFAULT_DATASET = Path(__file__).with_name("datasets") / "support-v1.json"

type NonEmptyText = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
type ScenarioId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]


class DatasetModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FactRule(DatasetModel):
    description: NonEmptyText
    pattern: NonEmptyText

    @field_validator("pattern")
    @classmethod
    def validate_pattern(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.PatternError:
            raise ValueError("Invalid factual check pattern.") from None
        return value


class ToolExpectation(DatasetModel):
    usage: Literal["required", "forbidden"]
    name: NonEmptyText | None = None
    order_id: Annotated[int, Field(gt=0, le=999999)] | None = None

    @model_validator(mode="after")
    def validate_usage(self) -> Self:
        if self.usage == "required" and (self.name is None or self.order_id is None):
            raise ValueError("A required tool needs a name and a synthetic order ID.")
        if self.usage == "forbidden" and (self.name is not None or self.order_id is not None):
            raise ValueError("A forbidden tool cannot specify a name or arguments.")
        return self


class Scenario(DatasetModel):
    id: ScenarioId
    source: Literal["day-05-original", "day-06"]
    category: NonEmptyText
    message: Annotated[NonEmptyText, StringConstraints(max_length=2000)]
    tool_calling_enabled: bool
    expected_http_status: Annotated[int, Field(ge=100, le=599)]
    expected_tool: ToolExpectation
    required_facts: list[FactRule]
    forbidden_claims: list[FactRule]
    criteria: Annotated[list[NonEmptyText], Field(min_length=1)]
    human_review_required: bool
    current_policy: Literal[
        "lookup", "missing_identifier", "ambiguous_identifier", "unsupported_action",
        "text_only", "tools_disabled",
    ]


class Dataset(DatasetModel):
    version: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")]
    synthetic_only: bool
    scenarios: Annotated[list[Scenario], Field(min_length=1)]

    @field_validator("synthetic_only")
    @classmethod
    def require_synthetic_data(cls, value: bool) -> bool:
        if not value:
            raise ValueError("The dataset must contain synthetic scenarios only.")
        return value

    @model_validator(mode="after")
    def reject_duplicate_ids(self) -> Self:
        ids = {scenario.id for scenario in self.scenarios}
        if len(ids) != len(self.scenarios):
            raise ValueError("Duplicate scenario identifiers.")
        return self


def load_dataset(path: Path = DEFAULT_DATASET) -> Dataset:
    return Dataset.model_validate_json(path.read_bytes())
