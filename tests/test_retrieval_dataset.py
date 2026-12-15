from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.retrieval.knowledge_base import Document, load_documents
from evals.retrieval_dataset import RetrievalDataset, load_retrieval_dataset


def test_packaged_dataset_matches_corpus_and_covers_retrieval_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    documents = load_documents()
    dataset = load_retrieval_dataset()
    dataset.validate_references(documents)

    assert dataset.version == "1.0.0"
    assert dataset.synthetic_only
    assert len(dataset.cases) == 30
    assert Counter(case.category for case in dataset.cases) == {
        "direct": 6, "paraphrase": 5, "policy_boundary": 5,
        "multi_document": 4, "ambiguous": 3, "unsupported": 7,
    }
    assert {doc_id for case in dataset.cases for doc_id in case.relevant_document_ids} == {
        document.document_id for document in documents
    }
    assert all(not case.relevant_document_ids and not case.sufficient_knowledge
               for case in dataset.cases if case.category == "unsupported")
    assert all(len(case.relevant_document_ids) >= 2 and not case.sufficient_knowledge
               for case in dataset.cases if case.category == "ambiguous")

    cases = {case.id: case for case in dataset.cases}
    assert cases["boundary-regret-or-defect"].relevant_document_ids == ["returns"]
    assert cases["boundary-defect-replacement"].relevant_document_ids == ["exchanges"]
    assert cases["boundary-card-statement"].relevant_document_ids == ["refunds"]
    assert cases["multi-return-inspection-pix"].expected_sections == {
        "returns": ["Conferência do item"], "refunds": ["Prazos por meio de pagamento"],
    }


def _case(**overrides: object) -> dict[str, object]:
    return {
        "id": "test-case", "query": "Qual é o prazo?", "category": "direct",
        "relevant_document_ids": ["policy"], "sufficient_knowledge": True,
        "rationale": "O documento indica o prazo.", **overrides,
    }


def _dataset(*cases: dict[str, object]) -> RetrievalDataset:
    return RetrievalDataset.model_validate({"version": "1.0.0", "synthetic_only": True, "cases": list(cases)})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"query": " \t"}, "query"),
        ({"rationale": ""}, "rationale"),
        ({"category": "unknown"}, "category"),
        ({"sufficient_knowledge": "true"}, "sufficient_knowledge"),
        ({"relevant_document_ids": ["policy", "policy"]}, "Duplicate relevant document"),
        ({"relevant_document_ids": []}, "Too few relevant documents"),
        ({"expected_sections": {"other": ["Prazo"]}}, "sections must belong to relevant documents"),
        ({"expected_sections": {"policy": ["Prazo", "Prazo"]}}, "Duplicate expected section"),
        ({"expected_sections": {"policy": []}}, "expected_sections"),
        ({"category": "multi_document"}, "Too few relevant documents"),
        ({"category": "ambiguous", "sufficient_knowledge": False}, "Too few relevant documents"),
        ({"category": "ambiguous"}, "Knowledge sufficiency"),
        ({"category": "unsupported", "sufficient_knowledge": False}, "cannot label relevant documents"),
    ],
)
def test_rejects_invalid_retrieval_labels(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _dataset(_case(**overrides))


def test_rejects_duplicate_retrieval_case_identifiers() -> None:
    with pytest.raises(ValidationError, match="Duplicate retrieval case identifiers"):
        _dataset(_case(), _case(query="Outro texto"))


def test_rejects_unknown_document_references() -> None:
    dataset = _dataset(_case(relevant_document_ids=["unknown"]))
    with pytest.raises(ValueError, match="test-case references unknown document: unknown"):
        dataset.validate_references(load_documents())


def test_rejects_unknown_section_even_if_present_in_another_document() -> None:
    dataset = _dataset(_case(expected_sections={"policy": ["Prazo"]}))
    documents = [Document("policy", "policy.md", "## Regras"), Document("other", "other.md", "## Prazo")]
    with pytest.raises(ValueError, match="test-case references unknown section in policy: Prazo"):
        dataset.validate_references(documents)


def test_valid_section_and_unsupported_case_can_be_loaded_together() -> None:
    dataset = _dataset(
        _case(expected_sections={"policy": ["Prazo"]}),
        _case(id="unrelated", query="Qual é a capital do Japão?", category="unsupported",
              relevant_document_ids=[], sufficient_knowledge=False),
    )
    dataset.validate_references([Document("policy", "policy.md", "# Política\n## Prazo")])
