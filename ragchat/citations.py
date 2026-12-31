"""Citation handling and cheap, deterministic hallucination checks.

* ``[n]`` markers produced by the LLM are *validated* against the passages that were
  actually retrieved; invented numbers are stripped.
* ``best_snippet`` picks the sentence window of a chunk that best matches the query,
  so the UI can show *the relevant evidence*, not just a chunk id.
* ``unsupported_numbers`` flags figures in an answer that never appear in the sources
  - a fast guard against the most damaging kind of hallucination.
"""

from __future__ import annotations

import re
from typing import Sequence

from .models import Citation, RetrievedChunk
from .textutil import tokenize

_MARKER = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LIST_PREFIX = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")


def extract_markers(text: str) -> list[int]:
    """Ordered, de-duplicated citation numbers found in ``text``."""
    seen: list[int] = []
    for match in _MARKER.finditer(text):
        for part in match.group(1).split(","):
            n = int(part.strip())
            if n not in seen:
                seen.append(n)
    return seen


_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.S)
_IMAGE = re.compile(r"!(?=\[)|<img\b[^>]*>", re.I)


def strip_images(text: str) -> str:
    """Turn Markdown images into plain links so nothing is fetched automatically.

    A hostile document could ask the model to emit an image whose URL carries data.
    """
    return _IMAGE.sub("", text)


def sanitize_markers(text: str, valid: set[int]) -> str:
    """Drop citation numbers that do not refer to a supplied passage.

    Code spans and array indexing such as ``items[0]`` are left untouched.
    """
    parts = _CODE.split(text)
    for i in range(0, len(parts), 2):  # odd entries are code
        changed = False

        def repl(match: re.Match[str]) -> str:
            nonlocal changed
            nums = [int(p) for p in match.group(1).split(",")]
            keep = [n for n in nums if n in valid]
            start = match.start()
            if len(keep) == len(nums) or (start and (match.string[start - 1].isalnum()
                                                     or match.string[start - 1] == "_")):
                return match.group(0)
            changed = True
            return f"[{', '.join(map(str, keep))}]" if keep else ""

        out = _MARKER.sub(repl, parts[i])
        if changed:
            out = re.sub(r"(?<=\S)[ \t]{2,}", " ", out)
            out = re.sub(r" +([.,;:!?])", r"\1", out)
        parts[i] = out
    return "".join(parts)


def best_snippet(text: str, query: str, max_chars: int = 320) -> str:
    """The most query-relevant sentence window of ``text`` (<= ``max_chars``)."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
    terms = set(tokenize(query, drop_stopwords=True))
    scores = [len(terms & set(tokenize(s))) for s in sentences]
    best = max(range(len(sentences)), key=lambda i: (scores[i], -i))
    lo = hi = best
    snippet = sentences[best]
    if len(snippet) > max_chars:
        cut = snippet[:max_chars].rsplit(" ", 1)[0]
        return cut + "…"
    while True:
        grew = False
        if hi + 1 < len(sentences) and len(snippet) + 1 + len(sentences[hi + 1]) <= max_chars:
            hi += 1
            snippet = snippet + " " + sentences[hi]
            grew = True
        if lo - 1 >= 0 and len(snippet) + 1 + len(sentences[lo - 1]) <= max_chars:
            lo -= 1
            snippet = sentences[lo] + " " + snippet
            grew = True
        if not grew:
            break
    return ("… " if lo > 0 else "") + snippet + (" …" if hi < len(sentences) - 1 else "")


def build_citations(items: Sequence[RetrievedChunk], query: str, max_chars: int = 320) -> list[Citation]:
    """Number retrieved passages 1..n in the order they appear in the prompt."""
    return [
        Citation(
            number=i,
            doc_name=item.chunk.doc_name,
            locator=item.chunk.locator,
            snippet=best_snippet(item.chunk.text, query, max_chars),
            score=item.dense_score,
            chunk_id=item.chunk.chunk_id,
            url=item.chunk.url,
            doc_id=item.chunk.doc_id,
        )
        for i, item in enumerate(items, start=1)
    ]


def _numbers(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _NUMBER.findall(text):
        out.add(raw.replace(",", "").rstrip("."))
    return out


def unsupported_numbers(answer: str, context_texts: Sequence[str]) -> list[str]:
    """Numbers stated in ``answer`` that do not appear anywhere in the context.

    Citation markers and list numbering are ignored. This is a heuristic: derived
    values (sums, spelled-out numbers) can be flagged, so the UI words it softly.
    """
    body = _MARKER.sub("", answer)
    body = _LIST_PREFIX.sub("", body)
    known: set[str] = set()
    for t in context_texts:
        known |= _numbers(t)
    missing = [n for n in sorted(_numbers(body)) if n not in known]
    return missing
