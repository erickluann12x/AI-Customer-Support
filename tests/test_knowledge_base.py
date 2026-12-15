from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from app.retrieval import knowledge_base
from app.retrieval.knowledge_base import Document, chunk_documents, document_headings, load_documents


def test_loads_the_bundled_policy_set_from_another_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    documents = load_documents()
    assert tuple(document.document_id for document in documents) == (
        "account-access", "cancellation", "customer-support", "exchanges", "payments", "refunds",
        "returns", "shipping-delivery",
    )
    assert all(document.source_filename == f"{document.document_id}.md" for document in documents)
    assert all("Política fictícia para fins educacionais." in document.text for document in documents)
    assert "até sete dias corridos após o recebimento" in documents[6].text
    assert load_documents() == documents


def test_loads_only_the_manifest_in_filename_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(knowledge_base, "_KNOWLEDGE_BASE_DIR", tmp_path)
    monkeypatch.setattr(knowledge_base, "_DOCUMENT_FILENAMES", ("z.md", "a.md"))
    (tmp_path / "z.md").write_bytes("# Seção\r\n\r\nAtenção.\r\n".encode("utf-8-sig"))
    (tmp_path / "a.md").write_text("Política", encoding="utf-8")
    (tmp_path / "ignored.md").write_bytes(b"\xff")
    (tmp_path / "subdirectory").mkdir()
    (tmp_path / "subdirectory" / "ignored.md").write_bytes(b"\xff")

    assert load_documents() == (
        Document("a", "a.md", "Política"),
        Document("z", "z.md", "# Seção\n\nAtenção.\n"),
    )


@pytest.fixture
def policy_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(knowledge_base, "_KNOWLEDGE_BASE_DIR", tmp_path)
    monkeypatch.setattr(knowledge_base, "_DOCUMENT_FILENAMES", ("policy.md",))
    return tmp_path / "policy.md"


def test_rejects_missing_document(policy_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing knowledge base document: policy.md"):
        load_documents()


@pytest.mark.parametrize(
    ("content", "message"),
    [(b"\xff\xfe", "UTF-8"), (b"", "empty"), (b" \r\n\t", "empty"), (b"Texto\x00", "null character")],
)
def test_rejects_invalid_documents(policy_path: Path, content: bytes, message: str) -> None:
    policy_path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        load_documents()


def test_rejects_directory_at_expected_path(policy_path: Path) -> None:
    policy_path.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        load_documents()


def test_rejects_link_at_expected_path(policy_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == policy_path)
    with pytest.raises(ValueError, match="regular file"):
        load_documents()


def test_rejects_invalid_manifest_filename(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(knowledge_base, "_DOCUMENT_FILENAMES", ("../outside.md",))
    with pytest.raises(ValueError, match="Invalid knowledge base source filename"):
        load_documents()


def test_rejects_duplicate_document_identifiers_in_manifest(
    policy_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy_path.write_text("Política", encoding="utf-8")
    monkeypatch.setattr(knowledge_base, "_DOCUMENT_FILENAMES", ("policy.md", "policy.md"))
    with pytest.raises(ValueError, match="Duplicate document identifier: policy"):
        load_documents()


def test_heading_aware_chunking_preserves_metadata_and_document_order() -> None:
    first = Document(
        "sample", "sample.md",
        "Antes dos títulos.\r\n# Política\r\nAbertura.\r\n\r\n## Regras ##  \r\nDevolução.\r\n"
        "### Prazos\r\nSete dias.\r\n## Contato\r\nPelo portal.\r\n# Encerramento\r\n",
    )
    second = Document("other", "other.md", "Texto sem seção.")
    chunks = chunk_documents([first, second])

    assert [chunk.section for chunk in chunks] == [
        (), ("Política",), ("Política", "Regras"), ("Política", "Regras", "Prazos"),
        ("Política", "Contato"), ("Encerramento",), (),
    ]
    assert [chunk.text for chunk in chunks] == [
        "Antes dos títulos.", "# Política\n\nAbertura.", "## Regras ##\n\nDevolução.",
        "### Prazos\n\nSete dias.", "## Contato\n\nPelo portal.", "# Encerramento",
        "Texto sem seção.",
    ]
    assert [chunk.chunk_id for chunk in chunks] == [
        *(f"sample:{i:04d}" for i in range(1, 7)), "other:0001",
    ]
    assert [chunk.position for chunk in chunks] == [1, 2, 3, 4, 5, 6, 1]
    for chunk in chunks[:-1]:
        assert (chunk.document_id, chunk.source_filename) == ("sample", "sample.md")
    assert (chunks[-1].document_id, chunks[-1].source_filename) == ("other", "other.md")
    assert chunk_documents(iter([first, second])) == chunks
    assert document_headings(first) == {"Política", "Regras", "Prazos", "Contato", "Encerramento"}
    assert document_headings(Document("code", "code.md", "# C#  ##")) == {"C#"}
    assert "\r\n" in first.text


def test_prefers_paragraph_boundaries_and_packs_exact_fit() -> None:
    document = Document("doc", "doc.md", "# T\n p um. \n\t\n p dois. \n\n p três.")
    chunks = chunk_documents([document], max_chunk_chars=13)
    assert [chunk.text for chunk in chunks] == ["# T\n\np um.", "p dois.", "p três."]
    assert [chunk.text for chunk in chunk_documents([document], max_chunk_chars=16)] == [
        "# T\n\np um.", "p dois.\n\np três.",
    ]
    assert all(chunk.section == ("T",) for chunk in chunks)


@pytest.mark.parametrize("limit", [1, 2, 8, 16, 25, 60])
def test_oversized_sections_keep_non_whitespace_content_and_provenance(limit: int) -> None:
    text = "## Seção maior\n\nComeço com palavras.\nQuebra   interna.\n\n" + "ç" * 63 + " fim."
    document = Document("doc", "doc.md", text)
    chunks = chunk_documents([document], max_chunk_chars=limit)

    assert all(0 < len(chunk.text) <= limit and chunk.text.strip() for chunk in chunks)
    assert all(chunk.section == ("Seção maior",) for chunk in chunks)
    assert "".join("".join(chunk.text.split()) for chunk in chunks) == "".join(text.split())
    assert chunk_documents([document], max_chunk_chars=limit) == chunks


@pytest.mark.parametrize("limit", [True, 1.5, "10", None])
def test_rejects_invalid_chunk_size_type(limit: object) -> None:
    with pytest.raises(TypeError, match="integer"):
        chunk_documents([], max_chunk_chars=limit)


@pytest.mark.parametrize("limit", [0, -2])
def test_rejects_nonpositive_chunk_size(limit: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        chunk_documents([], max_chunk_chars=limit)


def test_chunker_rejects_empty_and_duplicate_documents() -> None:
    assert chunk_documents([]) == ()
    with pytest.raises(ValueError, match="empty"):
        chunk_documents([Document("doc", "doc.md", "\n \t ")])

    document = Document("doc", "doc.md", "texto")
    with pytest.raises(ValueError, match="Duplicate document identifier: doc"):
        chunk_documents([document, document])


def test_documents_and_chunks_are_immutable() -> None:
    document = Document("doc", "doc.md", "texto")
    (chunk,) = chunk_documents([document])

    with pytest.raises(FrozenInstanceError):
        document.text = "outro texto"
    with pytest.raises(FrozenInstanceError):
        chunk.position = 2
