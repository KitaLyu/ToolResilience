"""BM25 over Markdown passages, with line-based access to the original files."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from cs329z_hw1.pipelines.bm25 import BM25Index, build_bm25_index, search_bm25
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_tokens
from cs329z_hw1.types import DocWindow, SearchResult


_SNIPPET_LIMIT = 150
_WINDOW_LIMIT = 1500


@dataclass(frozen=True)
class DocChunk:
    doc_id: str
    title: str
    section: str
    start_line: int
    end_line: int
    text: str


@dataclass
class DocIndex:
    lines: dict[str, list[str]]
    chunks: list[DocChunk]
    bm25: BM25Index


def _chunks(doc_id: str, title: str, lines: list[str]) -> Iterator[DocChunk]:
    """Pack adjacent paragraphs within each section, retaining original blank lines."""
    section = ""
    start = end = 0
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        heading = line.startswith(("# ", "## "))
        if start and (heading or count_tokens("\n".join(lines[start - 1:number])) > _SNIPPET_LIMIT):
            yield DocChunk(doc_id, title, section, start, end, "\n".join(lines[start - 1:end]))
            start = 0
        if heading:
            section = line[3:].strip() if line.startswith("## ") else ""
        elif count_tokens(line) > _SNIPPET_LIMIT:
            # A future archive may contain paragraphs longer than one snippet.
            width = _SNIPPET_LIMIT * CHARS_PER_TOKEN
            for offset in range(0, len(line), width):
                yield DocChunk(doc_id, title, section, number, number, line[offset:offset + width])
        else:
            start = start or number
            end = number
    if start:
        yield DocChunk(doc_id, title, section, start, end, "\n".join(lines[start - 1:end]))


def build_doc_index(docs: list[dict]) -> DocIndex:
    lines = {doc["doc_id"]: doc["text"].splitlines() for doc in docs}
    chunks = [
        chunk
        for doc in docs
        for chunk in _chunks(doc["doc_id"], doc["title"], lines[doc["doc_id"]])
    ]
    texts = [f"{c.title}\n{c.section}\n{c.text}" for c in chunks]
    return DocIndex(lines, chunks, build_bm25_index(texts))


class LocatedResult(SearchResult):
    start_line: int
    end_line: int


def search_docs(index: DocIndex, query: str, k: int = 5) -> list[LocatedResult]:
    results: list[LocatedResult] = []
    for i, _ in search_bm25(index.bm25, query, k):
        chunk = index.chunks[i]
        results.append(LocatedResult(
            doc_id=chunk.doc_id, title=chunk.title, snippet=chunk.text,
            start_line=chunk.start_line, end_line=chunk.end_line,
        ))
    return results


def read_doc(
    index: DocIndex, doc_id: str, start_line: int = 1, *, limit: int = _WINDOW_LIMIT
) -> DocWindow:
    if doc_id not in index.lines:
        raise ValueError(f"Unknown document ID: {doc_id!r}")
    lines = index.lines[doc_id]
    if not 1 <= start_line <= len(lines):
        raise ValueError(f"start_line must be between 1 and {len(lines)} for {doc_id}.")

    end = start_line - 1
    size = 0
    while end < len(lines):
        # Include the newline between consecutive lines. Never split a line on read.
        if end >= start_line:
            size += 1
        size += len(lines[end])
        if size > limit * CHARS_PER_TOKEN:
            break
        end += 1
    if end < start_line:
        raise ValueError(f"Line {start_line} exceeds the reading window.")
    return DocWindow(
        doc_id=doc_id, start_line=start_line, end_line=end, total_lines=len(lines),
        text="\n".join(lines[start_line - 1:end]),
    )
