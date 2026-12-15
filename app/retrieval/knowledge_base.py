"""Load and chunk the bundled synthetic Markdown knowledge base."""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import knowledge_base

DEFAULT_MAX_CHUNK_CHARS = 480
_KNOWLEDGE_BASE_DIR = Path(knowledge_base.__file__).parent
_DOCUMENT_FILENAMES = (
    "account-access.md", "cancellation.md", "customer-support.md", "exchanges.md",
    "payments.md", "refunds.md", "returns.md", "shipping-delivery.md",
)
_DOCUMENT_FILENAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\.md")
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)$")
_CLOSING_HASHES = re.compile(r"[ \t]#+$")
_PARAGRAPH_BREAK = re.compile(r"\n(?:[ \t]*\n)+")
_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Document:
    document_id: str
    source_filename: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    source_filename: str
    section: tuple[str, ...]
    position: int
    text: str


def load_documents() -> tuple[Document, ...]:
    """Read the fixed set of packaged Markdown files, in filename order."""
    if _KNOWLEDGE_BASE_DIR.is_symlink() or _KNOWLEDGE_BASE_DIR.is_junction():
        raise ValueError("The knowledge base directory cannot be a link.")

    documents: dict[str, Document] = {}
    for filename in sorted(_DOCUMENT_FILENAMES):
        if not _DOCUMENT_FILENAME.fullmatch(filename):
            raise ValueError("Invalid knowledge base source filename.")
        path = _KNOWLEDGE_BASE_DIR / filename
        document_id = path.stem
        if document_id in documents:
            raise ValueError(f"Duplicate document identifier: {document_id}")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Knowledge base document must be a regular file: {filename}")
        try:
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            raise FileNotFoundError(f"Missing knowledge base document: {filename}") from None
        except UnicodeDecodeError:
            raise ValueError(f"Knowledge base document is not valid UTF-8: {filename}") from None
        _validate_text(text, filename)
        documents[document_id] = Document(document_id, filename, text)
    return tuple(documents.values())


def document_headings(document: Document) -> frozenset[str]:
    """Return the section titles recognized by the chunker."""
    return frozenset(section[-1] for section, _ in _sections(document.text) if section)


def chunk_documents(
    documents: Iterable[Document], *, max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> tuple[Chunk, ...]:
    """Chunk in document order, then section and text order, without overlap."""
    if type(max_chunk_chars) is not int:
        raise TypeError("Maximum chunk size must be an integer number of characters.")
    if max_chunk_chars <= 0:
        raise ValueError("Maximum chunk size must be positive.")

    seen_ids: set[str] = set()
    chunks: list[Chunk] = []
    for document in documents:
        if document.document_id in seen_ids:
            raise ValueError(f"Duplicate document identifier: {document.document_id}")
        seen_ids.add(document.document_id)
        _validate_text(document.text, document.source_filename)
        position = 0
        for section, text in _sections(document.text):
            for chunk_text in _chunk_section(text, max_chunk_chars):
                position += 1
                chunks.append(Chunk(
                    f"{document.document_id}:{position:04d}", document.document_id,
                    document.source_filename, section, position, chunk_text,
                ))
    return tuple(chunks)


def _validate_text(text: str, filename: str) -> None:
    if not text.strip():
        raise ValueError(f"Knowledge base document is empty: {filename}")
    if "\x00" in text:
        raise ValueError(f"Knowledge base document contains a null character: {filename}")


def _sections(text: str) -> Iterator[tuple[tuple[str, ...], str]]:
    headings: list[tuple[int, str]] = []
    lines: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        match = _HEADING.fullmatch(line)
        if match is None:
            lines.append(line)
            continue
        markers, content = match.groups()
        title = _CLOSING_HASHES.sub("", content.rstrip()).strip()
        if not title:
            lines.append(line)
            continue
        if lines:
            yield tuple(heading for _, heading in headings), "\n".join(lines)
        level = len(markers)
        while headings and headings[-1][0] >= level:
            headings.pop()
        headings.append((level, title))
        lines = [line, ""]
    if lines:
        yield tuple(heading for _, heading in headings), "\n".join(lines)


def _chunk_section(text: str, limit: int) -> Iterator[str]:
    pending: list[str] = []
    length = 0
    for block in _PARAGRAPH_BREAK.split(text):
        paragraph = block.strip()
        if not paragraph:
            continue
        if pending and length + 2 + len(paragraph) > limit:
            yield "\n\n".join(pending)
            pending.clear()
            length = 0
        if len(paragraph) > limit:
            yield from _split_long_paragraph(paragraph, limit)
            continue
        length += len(paragraph) + (2 if pending else 0)
        pending.append(paragraph)
    if pending:
        yield "\n\n".join(pending)


def _split_long_paragraph(text: str, limit: int) -> Iterator[str]:
    start = end = 0
    for word in _WORD.finditer(text):
        if word.end() - start <= limit:
            end = word.end()
            continue
        if start < end:
            yield text[start:end]
        start, end = word.span()
        while end - start > limit:
            yield text[start:start + limit]
            start += limit
    if start < end:
        yield text[start:end]
