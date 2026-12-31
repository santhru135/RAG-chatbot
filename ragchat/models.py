"""Plain data containers shared across the pipeline (no behaviour, no I/O)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Page:
    """A unit of extracted text with an optional location.

    ``number`` is a real page number (PDF). Other formats use ``label``
    (e.g. ``"rows 11-20"`` for CSV or ``"Section: Refunds"`` for DOCX).
    """

    text: str
    number: int | None = None
    label: str = ""
    url: str = ""


@dataclass
class ParsedDocument:
    name: str
    doc_id: str
    kind: str  # pdf | docx | txt | md | csv | web
    size_bytes: int
    pages: list[Page]
    warnings: list[str] = field(default_factory=list)
    url: str = ""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    text: str
    index: int
    page: int | None = None
    label: str = ""
    url: str = ""

    @property
    def locator(self) -> str:
        """Human-readable position, e.g. ``"page 3"`` or ``"rows 1-12"`` or ``""``."""
        if self.page is not None:
            return f"page {self.page}"
        return self.label

    @property
    def search_text(self) -> str:
        """Text used for embedding / BM25: the chunk plus its section label (a cheap
        "contextual header" that helps retrieval for queries naming the section)."""
        if self.label and self.page is None:
            return f"{self.label}\n{self.text}"
        return self.text


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    name: str
    kind: str
    size_bytes: int
    n_chunks: int
    n_pages: int
    warnings: tuple[str, ...] = ()
    url: str = ""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    dense_score: float  # cosine similarity (embedding model)
    lexical_score: float  # raw BM25
    coverage: float  # idf-weighted share of query terms present in the chunk
    fused_score: float  # reciprocal-rank-fusion score


@dataclass(frozen=True)
class Citation:
    number: int  # the [n] marker used in the answer
    doc_name: str
    locator: str
    snippet: str
    score: float
    chunk_id: str = ""
    url: str = ""
    doc_id: str = ""


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str
    citations: list[Citation] = field(default_factory=list)  # every retrieved passage
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    text: str
    status: str  # grounded | uncited | refused | no_context | no_documents | general | extractive | error
    citations: list[Citation] = field(default_factory=list)  # all retrieved passages
    cited_numbers: list[int] = field(default_factory=list)  # numbers actually used in text
    standalone_question: str = ""
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # seconds


@dataclass(frozen=True)
class StreamEvent:
    kind: str  # "status" | "token" | "done"
    text: str = ""
    answer: Answer | None = None
