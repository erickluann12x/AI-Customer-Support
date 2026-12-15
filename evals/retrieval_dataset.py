"""Schema and corpus reference validation for the synthetic retrieval dataset."""

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from app.retrieval.knowledge_base import Document, document_headings, load_documents
from evals.dataset import DatasetModel, NonEmptyText, ScenarioId

DEFAULT_RETRIEVAL_DATASET = Path(__file__).with_name("datasets") / "retrieval-v1.json"


class RetrievalCase(DatasetModel):
    id: ScenarioId
    query: NonEmptyText
    category: Literal["direct", "paraphrase", "policy_boundary", "multi_document", "ambiguous", "unsupported"]
    relevant_document_ids: list[ScenarioId]
    expected_sections: dict[ScenarioId, Annotated[list[NonEmptyText], Field(min_length=1)]] = Field(
        default_factory=dict
    )
    sufficient_knowledge: bool
    rationale: NonEmptyText

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        relevant = set(self.relevant_document_ids)
        if len(relevant) != len(self.relevant_document_ids):
            raise ValueError("Duplicate relevant document identifier.")
        if not self.expected_sections.keys() <= relevant:
            raise ValueError("Expected sections must belong to relevant documents.")
        if any(len(titles) != len(set(titles)) for titles in self.expected_sections.values()):
            raise ValueError("Duplicate expected section title.")
        if self.sufficient_knowledge != (self.category not in {"ambiguous", "unsupported"}):
            raise ValueError("Knowledge sufficiency is inconsistent with the case category.")
        minimum_documents = 2 if self.category in {"multi_document", "ambiguous"} else 1
        if self.category == "unsupported":
            if relevant:
                raise ValueError("An unsupported case cannot label relevant documents.")
        elif len(relevant) < minimum_documents:
            raise ValueError("Too few relevant documents for the case category.")
        return self


class RetrievalDataset(DatasetModel):
    version: Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")]
    synthetic_only: Literal[True]
    cases: Annotated[list[RetrievalCase], Field(min_length=1)]

    @model_validator(mode="after")
    def reject_duplicate_case_ids(self) -> Self:
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("Duplicate retrieval case identifiers.")
        return self

    def validate_references(self, documents: Iterable[Document]) -> None:
        headings_by_document: dict[str, frozenset[str]] = {}
        for document in documents:
            if document.document_id in headings_by_document:
                raise ValueError(f"Duplicate document identifier: {document.document_id}")
            headings_by_document[document.document_id] = document_headings(document)
        for case in self.cases:
            for document_id in case.relevant_document_ids:
                if document_id not in headings_by_document:
                    raise ValueError(f"{case.id} references unknown document: {document_id}")
                for title in case.expected_sections.get(document_id, ()):
                    if title not in headings_by_document[document_id]:
                        raise ValueError(f"{case.id} references unknown section in {document_id}: {title}")


def load_retrieval_dataset() -> RetrievalDataset:
    dataset = RetrievalDataset.model_validate_json(DEFAULT_RETRIEVAL_DATASET.read_bytes())
    dataset.validate_references(load_documents())
    return dataset
