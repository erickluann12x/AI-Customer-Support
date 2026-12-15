"""Run retrieval-v1 against a single index in both query modes."""

import argparse
import asyncio
import re
from collections.abc import Sequence
from hashlib import blake2b
from pathlib import Path
from statistics import mean
from typing import Literal, TypedDict

from app.config import Settings
from app.providers.embedding_provider import (
    EmbeddingBatch, EmbeddingProvider, EmbeddingProviderError, EmbeddingResponseError,
    validate_embedding_inputs,
)
from app.providers.ollama_embedding_provider import OllamaEmbeddingProvider
from app.retrieval.knowledge_base import DEFAULT_MAX_CHUNK_CHARS
from app.retrieval.pipeline import (
    DEFAULT_EMBEDDING_BATCH_SIZE, RETRIEVAL_INSTRUCTION, RankedChunk, RetrievalIndex, ingest_knowledge_base,
)
from evals.retrieval_dataset import RetrievalCase, RetrievalDataset, load_retrieval_dataset
from evals.runner import report_json, write_report

_WORDS = re.compile(r"[^\W_]+")
_SIMULATED_DIMENSIONS = 512
_CUTOFF = 3


class _LexicalEmbeddingProvider:
    """Deterministic word counts in hash buckets for pipeline simulation."""

    async def embed(self, texts: Sequence[str]) -> EmbeddingBatch:
        vectors = []
        for text in validate_embedding_inputs(texts):
            vector = [0.0] * _SIMULATED_DIMENSIONS
            words = _WORDS.findall(text.casefold())
            for word in words:
                digest = blake2b(word.encode("utf-8"), digest_size=8).digest()
                vector[int.from_bytes(digest, "big") % (_SIMULATED_DIMENSIONS - 1)] += 1.0
            if not words:
                vector[-1] = 1.0
            vectors.append(tuple(vector))
        return tuple(vectors)


class ChunkRank(TypedDict):
    chunk_id: str
    document_id: str
    source_filename: str
    section: tuple[str, ...]
    score: float


class DocumentMetrics(TypedDict):
    hit_at_1: float
    hit_at_3: float
    recall_at_3: float
    reciprocal_rank: float


class CaseResult(TypedDict):
    id: str
    category: str
    sufficient_knowledge: bool
    relevant_document_ids: list[str]
    expected_sections: dict[str, list[str]]
    chunk_ranking: list[ChunkRank]
    document_ranking: list[str]
    document_metrics: DocumentMetrics | None
    covered_sections_at_chunk_3: dict[str, list[str]]
    error: str | None


def _document_metrics(ranking: list[str], relevant_ids: list[str]) -> DocumentMetrics | None:
    if not relevant_ids:
        return None
    relevant = set(relevant_ids)
    top_three_hits = len(relevant.intersection(ranking[:_CUTOFF]))
    first_rank = next((rank for rank, doc_id in enumerate(ranking, start=1) if doc_id in relevant), None)
    return {
        "hit_at_1": float(first_rank == 1),
        "hit_at_3": float(top_three_hits > 0),
        "recall_at_3": top_three_hits / len(relevant),
        "reciprocal_rank": 1 / first_rank if first_rank is not None else 0.0,
    }


def _error_category(error: EmbeddingProviderError) -> str:
    return "invalid_embedding" if isinstance(error, EmbeddingResponseError) else "provider_error"


async def _evaluate_case(index: RetrievalIndex, case: RetrievalCase, *, instructed: bool) -> CaseResult:
    hits: tuple[RankedChunk, ...] = ()
    error = None
    try:
        # Rank all chunks so multiple chunks from one document cannot hide another document in top-k.
        hits = await index.retrieve(case.query, top_k=index.chunk_count, instructed=instructed)
    except EmbeddingProviderError as exc:
        error = _error_category(exc)

    chunk_ranking: list[ChunkRank] = [
        {
            "chunk_id": hit.chunk.chunk_id, "document_id": hit.chunk.document_id,
            "source_filename": hit.chunk.source_filename, "section": hit.chunk.section, "score": hit.score,
        }
        for hit in hits
    ]
    document_ranking = list(dict.fromkeys(hit["document_id"] for hit in chunk_ranking))
    top_sections = {
        (hit["document_id"], hit["section"][-1]) for hit in chunk_ranking[:_CUTOFF] if hit["section"]
    }
    return {
        "id": case.id, "category": case.category, "sufficient_knowledge": case.sufficient_knowledge,
        "relevant_document_ids": case.relevant_document_ids, "expected_sections": case.expected_sections,
        "chunk_ranking": chunk_ranking, "document_ranking": document_ranking,
        "document_metrics": _document_metrics(document_ranking, case.relevant_document_ids),
        "covered_sections_at_chunk_3": {
            doc_id: [title for title in titles if (doc_id, title) in top_sections]
            for doc_id, titles in case.expected_sections.items()
        },
        "error": error,
    }


def _summarize(results: list[CaseResult]) -> dict[str, object]:
    metrics = [result["document_metrics"] for result in results if result["document_metrics"] is not None]
    expected_sections = sum(len(titles) for result in results for titles in result["expected_sections"].values())
    covered_sections = sum(
        len(titles) for result in results for titles in result["covered_sections_at_chunk_3"].values()
    )
    return {
        "document_metric_denominator": len(metrics),
        "hit_at_1": mean(metric["hit_at_1"] for metric in metrics) if metrics else None,
        "hit_at_3": mean(metric["hit_at_3"] for metric in metrics) if metrics else None,
        "recall_at_3": mean(metric["recall_at_3"] for metric in metrics) if metrics else None,
        "mean_reciprocal_rank": mean(metric["reciprocal_rank"] for metric in metrics) if metrics else None,
        "section_coverage_at_chunk_3": {
            "covered": covered_sections, "expected": expected_sections,
            "fraction": covered_sections / expected_sections if expected_sections else None,
        },
    }


async def evaluate_retrieval(
    dataset: RetrievalDataset, provider: EmbeddingProvider, *,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE, max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    execution: Literal["injected", "simulated", "local_ollama"] = "injected", model: str | None = None,
) -> dict[str, object]:
    """Build one index and report both rankings, keeping expected provider failures visible."""
    modes: dict[str, object] = {}
    report: dict[str, object] = {
        "dataset_version": dataset.version, "case_count": len(dataset.cases),
        "unsupported_count": sum(case.category == "unsupported" for case in dataset.cases),
        "execution": execution, "model": model, "batch_size": batch_size, "max_chunk_chars": max_chunk_chars,
        "query_instruction": RETRIEVAL_INSTRUCTION, "index": None, "modes": modes,
    }
    try:
        index = await ingest_knowledge_base(provider, batch_size=batch_size, max_chunk_chars=max_chunk_chars)
    except EmbeddingProviderError as error:
        report.update(status="ingestion_error", ingestion_error=_error_category(error))
        return report

    report["index"] = {
        "document_count": index.document_count, "chunk_count": index.chunk_count,
        "embedding_dimensions": index.embedding_dimensions,
    }
    error_count = 0
    for mode, instructed in (("plain", False), ("instructed", True)):
        results = [await _evaluate_case(index, case, instructed=instructed) for case in dataset.cases]
        mode_errors = sum(result["error"] is not None for result in results)
        error_count += mode_errors
        modes[mode] = {
            "error_count": mode_errors,
            "answerable_metrics": _summarize([result for result in results if result["sufficient_knowledge"]]),
            "ambiguous_coverage": _summarize([result for result in results if result["category"] == "ambiguous"]),
            "cases": results,
        }
    report.update(status="query_errors" if error_count else "completed", query_error_count=error_count)
    return report


async def run_local(
    dataset: RetrievalDataset, *, allow_local_inference: bool = False,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE, max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> dict[str, object]:
    if not allow_local_inference:
        raise ValueError("Local embedding inference requires explicit opt-in.")
    settings = Settings()
    return await evaluate_retrieval(
        dataset, OllamaEmbeddingProvider(settings), execution="local_ollama", model=settings.ollama_embedding_model,
        batch_size=batch_size, max_chunk_chars=max_chunk_chars,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthetic Portuguese retrieval cases.")
    parser.add_argument("--local", action="store_true", help="Explicitly enable local Ollama embeddings.")
    parser.add_argument("--output", type=Path, help="Write a new JSON report file. Defaults to stdout.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_EMBEDDING_BATCH_SIZE)
    parser.add_argument("--max-chunk-chars", type=int, default=DEFAULT_MAX_CHUNK_CHARS)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_chunk_chars <= 0:
        parser.error("Batch size and maximum chunk size must be positive.")
    try:
        dataset = load_retrieval_dataset()
        if args.local:
            report = asyncio.run(run_local(
                dataset, allow_local_inference=True, batch_size=args.batch_size, max_chunk_chars=args.max_chunk_chars,
            ))
        else:
            report = asyncio.run(evaluate_retrieval(
                dataset, _LexicalEmbeddingProvider(), execution="simulated", model="hashed-word-counts-v1",
                batch_size=args.batch_size, max_chunk_chars=args.max_chunk_chars,
            ))
        if args.output is None:
            print(report_json(report), end="")
        else:
            write_report(report, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if report["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
