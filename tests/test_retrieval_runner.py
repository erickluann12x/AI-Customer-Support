import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.config import Settings
from app.providers.embedding_provider import EmbeddingBatch, EmbeddingProviderError
from app.retrieval.knowledge_base import chunk_documents, load_documents
from evals import retrieval_runner
from evals.retrieval_dataset import RetrievalCase, RetrievalDataset
from evals.retrieval_runner import evaluate_retrieval, run_local

pytestmark = pytest.mark.anyio


def _dataset() -> RetrievalDataset:
    def case(case_id: str, **labels: object) -> RetrievalCase:
        return RetrievalCase.model_validate({"id": case_id, "query": case_id, "rationale": "Sintético.", **labels})

    return RetrievalDataset(version="1.0.0", synthetic_only=True, cases=[
        case("multi", category="multi_document", sufficient_knowledge=True,
             relevant_document_ids=["returns", "refunds", "exchanges", "payments"],
             expected_sections={"returns": ["Prazo e condições"], "refunds": ["Consulta do andamento"]}),
        case("second", category="direct", sufficient_knowledge=True, relevant_document_ids=["refunds"]),
        case("failure", category="direct", sufficient_knowledge=True, relevant_document_ids=["returns"],
             expected_sections={"returns": ["Como enviar a devolução"]}),
        case("ambiguous", category="ambiguous", sufficient_knowledge=False,
             relevant_document_ids=["returns", "cancellation"], expected_sections={"returns": ["Prazo e condições"]}),
        case("unsupported", category="unsupported", sufficient_knowledge=False, relevant_document_ids=[]),
    ])


class FixedProvider:
    def __init__(self) -> None:
        preferred = {
            "returns:0002": (1.0, 0.0), "returns:0003": (1.0, 0.0), "returns:0004": (1.0, 0.0),
            "refunds:0004": (0.9, 0.1), "exchanges:0002": (0.7, 0.3),
        }
        self._vectors = {
            chunk.text: preferred.get(chunk.chunk_id, (0.0, 1.0)) for chunk in chunk_documents(load_documents())
        }
        self.batch_sizes: list[int] = []
        self.queries: list[str] = []

    async def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        if all(text in self._vectors for text in texts):
            self.batch_sizes.append(len(texts))
            return tuple(self._vectors[text] for text in texts)
        (query,) = texts
        self.queries.append(query)
        if query.endswith("failure"):
            raise EmbeddingProviderError("private transport detail")
        return ((1.0, 0.0),)


async def test_compares_both_modes_on_one_index_and_preserves_metric_denominators() -> None:
    provider = FixedProvider()
    report = await evaluate_retrieval(_dataset(), provider, batch_size=10)
    assert provider.batch_sizes == [10, 10, 10, 3]
    assert provider.queries[:5] == [case.query for case in _dataset().cases]
    assert all(query.startswith("Instruct: ") for query in provider.queries[5:])
    assert report["status"] == "query_errors"
    assert report["unsupported_count"] == 1
    assert report["query_error_count"] == 2

    for mode in report["modes"].values():
        assert mode["error_count"] == 1
        primary = mode["answerable_metrics"]
        assert primary["document_metric_denominator"] == 3
        assert primary["hit_at_1"] == pytest.approx(1 / 3)
        assert primary["hit_at_3"] == pytest.approx(2 / 3)
        assert primary["recall_at_3"] == pytest.approx((0.75 + 1) / 3)
        assert primary["mean_reciprocal_rank"] == pytest.approx(0.5)
        assert primary["section_coverage_at_chunk_3"] == {"covered": 1, "expected": 3, "fraction": 1 / 3}

        multi, second, failed, ambiguous, unsupported = mode["cases"]
        assert [hit["chunk_id"] for hit in multi["chunk_ranking"][:3]] == ["returns:0002", "returns:0003", "returns:0004"]
        assert multi["document_ranking"][:3] == ["returns", "refunds", "exchanges"]
        assert multi["covered_sections_at_chunk_3"] == {"returns": ["Prazo e condições"], "refunds": []}
        assert second["document_metrics"]["reciprocal_rank"] == 0.5
        assert failed["error"] == "provider_error"
        assert failed["document_metrics"]["recall_at_3"] == 0
        assert failed["chunk_ranking"] == []
        assert ambiguous["sufficient_knowledge"] is False
        assert mode["ambiguous_coverage"]["document_metric_denominator"] == 1
        assert mode["ambiguous_coverage"]["recall_at_3"] == 0.5
        assert unsupported["document_metrics"] is None
        assert unsupported["chunk_ranking"][0]["score"] == 1
    assert "private transport detail" not in json.dumps(report)


async def test_ingestion_error_is_explicit_and_no_queries_run() -> None:
    class FailedProvider:
        async def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
            raise EmbeddingProviderError("private failure")

    report = await evaluate_retrieval(_dataset(), FailedProvider())
    assert report["status"] == "ingestion_error"
    assert report["ingestion_error"] == "provider_error"
    assert report["index"] is None
    assert report["modes"] == {}


async def test_local_requires_opt_in_before_provider_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_ollama(settings: Settings) -> FixedProvider:
        pytest.fail("local provider constructed before opt-in")

    monkeypatch.setattr(retrieval_runner, "OllamaEmbeddingProvider", fake_ollama)
    with pytest.raises(ValueError, match="explicit opt-in"):
        await run_local(_dataset())


async def test_local_mode_uses_existing_default_with_mock_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FixedProvider()

    def fake_ollama(settings: Settings) -> FixedProvider:
        assert settings.ollama_embedding_model == "qwen3-embedding:0.6b"
        return provider

    monkeypatch.setattr(retrieval_runner, "OllamaEmbeddingProvider", fake_ollama)
    report = await run_local(_dataset(), allow_local_inference=True)
    assert report["execution"] == "local_ollama"
    assert report["model"] == "qwen3-embedding:0.6b"
    assert len(provider.queries) == 10


def test_cli_defaults_to_simulation_and_writes_reproducible_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    outputs = (tmp_path / "first.json", tmp_path / "second.json")
    monkeypatch.setattr(retrieval_runner, "load_retrieval_dataset", _dataset)

    def fail_if_local(settings: Settings) -> FixedProvider:
        pytest.fail("simulated mode must not construct the Ollama provider")

    monkeypatch.setattr(retrieval_runner, "OllamaEmbeddingProvider", fail_if_local)
    for output in outputs:
        monkeypatch.setattr(sys, "argv", ["retrieval_runner", "--output", str(output)])
        retrieval_runner.main()
    report = json.loads(outputs[0].read_bytes())
    assert report["execution"] == "simulated"
    assert report["status"] == "completed"
    assert report["case_count"] == 5
    assert report["index"]["chunk_count"] == 33
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
