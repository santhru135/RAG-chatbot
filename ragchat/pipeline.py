"""The RAG pipeline: ingestion, retrieval, grounded generation, citations.

This is the single entry point the UI (and the evaluation harness) talks to. It is
framework-agnostic: no Streamlit, no global state. One ``RAGPipeline`` == one user
session == one private in-memory document store.

Answering a question, step by step
----------------------------------
1. validate the question
2. **condense** follow-ups into a standalone question (conversation memory)
3. **retrieve** (hybrid search -> relevance gate -> MMR)
4. if nothing relevant: refuse *without calling the LLM* (strict mode) - zero hallucination
5. build a numbered, delimited context and a grounded prompt
6. **stream** the answer
7. **validate**: strip invented citations, detect refusals, flag unsupported figures
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

from .chunking import chunk_document
from .citations import (
    build_citations,
    extract_markers,
    sanitize_markers,
    strip_images,
    unsupported_numbers,
)
from .config import Settings
from .embeddings import Embedder
from .errors import ExtractionError, LimitExceededError, LLMError, RagChatError
from .ingestion import FirecrawlClient, load_document, load_website, validate_url
from .llm import LLM
from .memory import condense_question, needs_condensing, recent_history
from .models import Answer, DocumentInfo, Message, ParsedDocument, RetrievedChunk, StreamEvent
from .prompts import (
    GENERAL_PREFIX,
    MAX_CONTEXT_CHARS,
    REFUSAL,
    build_answer_messages,
    build_general_messages,
    format_context,
)
from .retrieval import RetrievalConfig, RetrievalResult, Retriever
from .textutil import tokenize
from .vectorstore import ChunkStore

logger = logging.getLogger(__name__)

NO_CONTEXT_REPLY = REFUSAL + " Try rephrasing, or upload a document that covers this topic."
NO_DOCUMENTS_REPLY = "Please upload at least one document first (or load the sample documents)."


@dataclass(frozen=True)
class AskOptions:
    """Per-question settings the user can change in the UI."""

    top_k: int | None = None
    strict: bool = True  # True: answer only from documents
    use_memory: bool = True
    min_dense: float | None = None
    mode: str = "hybrid"
    doc_ids: tuple[str, ...] | None = None  # None -> search everything


_OVERVIEW = re.compile(
    r"\b(summar\w*|overview|tl;?dr|outline|main (topics|points|ideas|themes)|key (points|takeaways|topics)|about)\b", re.I)
_GENERIC = frozenset(tokenize(
    "summarize summarise summary overview tldr tl dr outline main topics points ideas themes key takeaways about "
    "document documents doc docs file files website websites site web page pages content contents knowledge base "
    "uploaded loaded indexed covered cover covers discuss discussed contain contains everything all whole entire "
    "first second third give me of the in this these what is are it a an brief briefly short can you please"))


def overview_scope(question: str, documents: Sequence[DocumentInfo]) -> list[str] | None:
    """Return the document ids for a whole-document request, or None for a normal question.

    "Summarise the handbook" qualifies; "summarise the leave policy" names a topic and
    goes through ordinary retrieval.
    """
    if not documents or not _OVERVIEW.search(question):
        return None
    words = set(tokenize(question))
    named = [d for d in documents if words & (set(tokenize(re.sub(r"[_./\-]", " ", d.name))) - _GENERIC)]
    name_words = {w for d in named for w in tokenize(re.sub(r"[_./\-]", " ", d.name))}
    if words - _GENERIC - name_words:
        return None
    chosen = named or list(documents)
    for index, ordinal in enumerate(("first", "second", "third")):
        if ordinal in words and index < len(documents):
            chosen = [documents[index]]
    return [d.doc_id for d in chosen]


class RAGPipeline:
    def __init__(self, settings: Settings, embedder: Embedder, llm: LLM | None = None,
                 storage_dir: Path | None = None):
        self.settings = settings
        self.embedder = embedder
        self.llm = llm  # None -> retrieval-only (extractive) mode
        self.storage_dir = storage_dir  # None -> in memory only
        self.store = ChunkStore(embedder, backend=settings.vector_backend)
        self.retriever = Retriever(self.store, embedder)
        if storage_dir is not None:
            self.store.load(storage_dir)

    # ------------------------------------------------------------- documents
    def documents(self) -> list[DocumentInfo]:
        return self.store.documents()

    def add_file(self, name: str, data: bytes) -> tuple[DocumentInfo, bool]:
        """Parse and index a file. Identical bytes are a no-op (``newly_added`` False)."""
        s = self.settings
        doc = load_document(name, data, max_bytes=s.max_upload_bytes, max_pdf_pages=s.max_pdf_pages,
                            csv_target_chars=s.chunk_size)
        existing = self.store.get_document(doc.doc_id)
        if existing:
            return existing, False
        unique = self._unique_name(doc.name)
        if unique != doc.name:
            doc.warnings.append(f"A different file named '{doc.name}' is already loaded. "
                                "Remove the old one if this is a newer version.")
            doc.name = unique
        return self._index(doc), True

    def add_url(self, url: str, client: FirecrawlClient, max_pages: int | None = None,
                max_depth: int | None = None, progress=None) -> tuple[DocumentInfo, bool]:
        """Crawl and index a website. Submitting the same URL again refreshes it.

        Returns ``(info, newly_added)``.
        """
        s = self.settings
        url = validate_url(url)
        pages = min(max_pages or s.crawl_max_pages, s.crawl_max_pages)
        depth = s.crawl_max_depth if max_depth is None else min(max_depth, s.crawl_max_depth)
        existing = next((d for d in self.documents() if d.url == url), None)
        if existing is None:
            self._check_file_limit()  # fail before spending crawl credits
        doc = load_website(url, client, pages, depth, progress)
        if progress:
            progress(f"Embedding {len(doc.pages)} page(s)")
        return self._index(doc, replace=existing is not None), existing is None

    def _check_file_limit(self) -> None:
        if len(self.documents()) >= self.settings.max_files:
            raise LimitExceededError(f"You can load at most {self.settings.max_files} sources. Remove one first.")

    def _index(self, doc: ParsedDocument, replace: bool = False) -> DocumentInfo:
        s = self.settings
        if not replace:
            self._check_file_limit()
        chunks = chunk_document(doc, s.chunk_size, s.chunk_overlap)
        if not chunks:
            raise ExtractionError(f"'{doc.name}' contains no readable text.")
        current = sum(1 for c in self.store.chunks if not (replace and c.doc_id == doc.doc_id))
        if current + len(chunks) > s.max_total_chunks:
            raise LimitExceededError(f"This would exceed the {s.max_total_chunks}-chunk limit. Remove a source first.")
        info = DocumentInfo(doc_id=doc.doc_id, name=doc.name, kind=doc.kind, size_bytes=doc.size_bytes,
                            n_chunks=len(chunks), n_pages=len(doc.pages), warnings=tuple(doc.warnings), url=doc.url)
        t0 = time.perf_counter()
        self.store.add_document(info, chunks, replace=replace)
        self._save()
        logger.info("Indexed %s: kind=%s pages=%d chunks=%d in %.2fs",
                    doc.doc_id, doc.kind, len(doc.pages), len(chunks), time.perf_counter() - t0)
        return info

    def _save(self) -> None:
        if self.storage_dir is None:
            return
        try:
            self.store.save(self.storage_dir)
        except OSError as exc:
            logger.error("Could not save the knowledge base: %s", type(exc).__name__)
            raise RagChatError("The change applied, but could not be saved to disk.") from exc

    def _unique_name(self, name: str) -> str:
        taken = {d.name for d in self.store.documents()}
        if name not in taken:
            return name
        stem, dot, ext = name.rpartition(".")
        stem, ext = (stem, "." + ext) if dot else (name, "")
        n = 2
        while f"{stem} ({n}){ext}" in taken:
            n += 1
        return f"{stem} ({n}){ext}"

    def remove_document(self, doc_id: str) -> bool:
        removed = self.store.remove_document(doc_id)
        if removed:
            self._save()
        return removed

    def reset(self) -> None:
        self.store.clear()
        self._save()

    # ------------------------------------------------------------- retrieval
    def retrieval_config(self, opts: AskOptions) -> RetrievalConfig:
        s = self.settings
        if opts.min_dense is not None:
            min_dense = opts.min_dense
        elif s.min_dense_score is not None:
            min_dense = s.min_dense_score
        else:
            min_dense = self.embedder.default_min_score
        return RetrievalConfig(
            top_k=opts.top_k or s.top_k,
            pool=max(s.candidate_pool, opts.top_k or s.top_k),
            mode=opts.mode,
            min_dense=min_dense,
            min_coverage=s.min_lexical_coverage,
            mmr_lambda=s.mmr_lambda,
        )

    # ---------------------------------------------------------------- asking
    def ask(self, question: str, history: Sequence[Message] = (), opts: AskOptions | None = None) -> Answer:
        """Non-streaming convenience wrapper (used by tests and evaluation)."""
        answer: Answer | None = None
        for event in self.ask_stream(question, history, opts):
            if event.kind == "done":
                answer = event.answer
        assert answer is not None
        return answer

    def ask_stream(
        self, question: str, history: Sequence[Message] = (), opts: AskOptions | None = None
    ) -> Iterator[StreamEvent]:
        opts = opts or AskOptions()
        question = question.strip()
        if not question:
            raise RagChatError("Please type a question.")
        if len(question) > self.settings.max_question_chars:
            raise RagChatError(f"Questions are limited to {self.settings.max_question_chars} characters.")
        if len(self.store) == 0:
            yield StreamEvent("done", answer=Answer(NO_DOCUMENTS_REPLY, "no_documents"))
            return

        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        selected = [d for d in self.documents() if opts.doc_ids is None or d.doc_id in opts.doc_ids]
        turns = recent_history(history, self.settings.history_turns,
                               {d.doc_id for d in selected}) if opts.use_memory else []

        # -- 2. condense follow-up ------------------------------------------------
        standalone = question
        if self.llm is not None and needs_condensing(question, turns):
            yield StreamEvent("status", "Understanding your question…")
            t = time.perf_counter()
            standalone = condense_question(self.llm, question, turns)
            timings["condense"] = time.perf_counter() - t

        # -- 3. retrieve ----------------------------------------------------------
        yield StreamEvent("status", "Searching your sources…")
        t = time.perf_counter()
        scope = overview_scope(standalone, selected)
        if scope is None:
            result = self.retriever.retrieve(standalone, self.retrieval_config(opts), opts.doc_ids)
        else:
            limit = max(1, MAX_CONTEXT_CHARS // (self.settings.chunk_size + 100))
            result = RetrievalResult(items=self.retriever.overview(scope, limit))
        timings["retrieve"] = time.perf_counter() - t
        items = result.items
        context, used = format_context(items)
        items = items[:used]  # cite only what the model will actually see
        citations = build_citations(items, standalone)
        partial = scope is not None and len(items) < sum(1 for c in self.store.chunks if c.doc_id in scope)

        def finish(text: str, status: str, cited: list[int] | None = None, warnings: list[str] | None = None) -> Answer:
            timings["total"] = time.perf_counter() - t_start
            logger.info(
                "answered status=%s retrieved=%d gated=%d timings=%s",
                status, len(items), result.n_gated, {k: round(v, 2) for k, v in timings.items()},
            )
            return Answer(
                text=text,
                status=status,
                citations=citations,
                cited_numbers=cited or [],
                standalone_question=standalone,
                warnings=warnings or [],
                timings=dict(timings),
            )

        # -- 4. nothing relevant ----------------------------------------------------
        if not items:
            if opts.strict or self.llm is None:
                yield StreamEvent("done", answer=finish(NO_CONTEXT_REPLY, "no_context"))
                return
            messages = build_general_messages(question, turns)
            context_texts: list[str] = []
            valid: set[int] = set()
        elif self.llm is None:
            yield StreamEvent("done", answer=self._extractive_answer(items, citations, finish))
            return
        else:
            valid = set(range(1, used + 1))
            context_texts = [i.chunk.text for i in items]
            messages = build_answer_messages(question, context, turns, allow_general=not opts.strict,
                                             overview=scope is not None)

        # -- 6. generate --------------------------------------------------------------
        yield StreamEvent("status", "Writing the answer…")
        t = time.perf_counter()
        parts: list[str] = []
        try:
            for token in self.llm.stream(messages):
                parts.append(token)
                yield StreamEvent("token", token)
        except LLMError as exc:
            timings["generate"] = time.perf_counter() - t
            yield StreamEvent("done", answer=finish(exc.user_message, "error", warnings=["The answer could not be completed."]))
            return
        timings["generate"] = time.perf_counter() - t

        # -- 7. validate ----------------------------------------------------------------
        raw = "".join(parts).strip()
        text = strip_images(sanitize_markers(raw, valid))
        cited = [n for n in extract_markers(text) if n in valid]
        warnings: list[str] = []
        if partial:
            warnings.append(f"Summary based on {len(items)} excerpts sampled across the source, not every passage.")
        lowered = text.lower()
        if REFUSAL.lower() in lowered[: len(REFUSAL) + 40]:
            status = "refused"
        elif GENERAL_PREFIX.lower() in lowered:
            status = "general"
            warnings.append("Part of this answer comes from general knowledge, not from your documents.")
        elif cited:
            status = "grounded"
        else:
            status = "uncited"
            if items:
                warnings.append("This answer has no citations. Verify it against the sources below.")
        if status in ("grounded", "uncited", "general") and context_texts:
            # check figures against the passages the answer cites, not merely anything retrieved
            missing = unsupported_numbers(text, [context_texts[n - 1] for n in cited] or context_texts)
            if missing:
                warnings.append(
                    "Some figures (" + ", ".join(missing[:5]) + ") were not found verbatim in the sources."
                )
        if not text:
            status, text = "error", "The model returned an empty answer. Please try again."
        yield StreamEvent("done", answer=finish(text, status, cited, warnings))

    # ------------------------------------------------------------ no-LLM mode
    @staticmethod
    def _extractive_answer(items: Sequence[RetrievedChunk], citations, finish) -> Answer:
        lines = ["**Retrieval-only mode** (no LLM API key configured). Most relevant passages:\n"]
        for cit in citations[:3]:
            where = f"{cit.doc_name}, {cit.locator}" if cit.locator else cit.doc_name
            lines.append(f"- {cit.snippet} [{cit.number}] *({where})*")
        cited = [c.number for c in citations[:3]]
        return finish("\n".join(lines), "extractive", cited)


