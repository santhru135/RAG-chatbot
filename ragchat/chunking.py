"""Recursive, boundary-aware text chunking.

Why our own splitter? We need (a) chunks that never cross a page/section
boundary so every chunk has an exact citation location, and (b) a splitter that
is fully unit-testable without heavy dependencies. The algorithm is the same
idea as LangChain's ``RecursiveCharacterTextSplitter``: try the coarsest
separator first (paragraphs), fall back to finer ones (lines, sentences, words)
only for pieces that are still too large, then merge pieces back up to
``chunk_size`` characters with a small ``overlap`` so context is not lost at the
seams.
"""

from __future__ import annotations

import re

from .models import Chunk, ParsedDocument

_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


def _split_keep(text: str, sep: str) -> list[str]:
    """Split on ``sep`` but keep the separator at the end of each piece."""
    parts = text.split(sep)
    pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
    return [p for p in pieces if p]


def _split_recursive(text: str, size: int, seps: tuple[str, ...]) -> list[str]:
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(seps):
        if sep == "":
            return [text[j : j + size] for j in range(0, len(text), size)]
        if sep in text:
            rest = seps[i + 1 :]
            out: list[str] = []
            for piece in _split_keep(text, sep):
                out.extend(_split_recursive(piece, size, rest) if len(piece) > size else [piece])
            return out
    return [text]  # unreachable because "" is the last separator


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    window: list[str] = []
    window_len = 0
    for piece in pieces:
        if window and window_len + len(piece) > size:
            chunks.append("".join(window).strip())
            # keep a tail of at most ``overlap`` chars as the start of the next chunk
            while window and (window_len > overlap or window_len + len(piece) > size):
                window_len -= len(window.pop(0))
        window.append(piece)
        window_len += len(piece)
    if window:
        chunks.append("".join(window).strip())
    return chunks


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_size`` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    for is_table, block in _blocks(text):
        if is_table and len(block) > chunk_size:
            chunks.extend(_split_table(block, chunk_size))
        else:
            chunks.extend(_merge(_split_recursive(block, chunk_size, _SEPARATORS), chunk_size, overlap))
    return [c for c in chunks if re.search(r"\w", c)]


_TABLE = re.compile(r"(?m)^\|.*\|[ \t]*\n\|[ \t:|-]+\|[ \t]*(?:\n\|.*\|[ \t]*)+")


def _blocks(text: str) -> list[tuple[bool, str]]:
    """Cut ``text`` into prose and *oversized-capable* Markdown table blocks."""
    out: list[tuple[bool, str]] = []
    last = 0
    for match in _TABLE.finditer(text):
        if len(match.group(0)) <= 200:  # tiny tables stay with their surrounding prose
            continue
        out.append((False, text[last : match.start()].strip()))
        out.append((True, match.group(0)))
        last = match.end()
    out.append((False, text[last:].strip()))
    return [(t, b) for t, b in out if b]


def _split_table(table: str, size: int) -> list[str]:
    """Split a Markdown table by rows, repeating the header so every chunk keeps column names."""
    lines = table.splitlines()
    header = "\n".join(lines[:2])
    chunks: list[str] = []
    rows: list[str] = []
    for row in lines[2:]:
        if rows and len(header) + sum(len(r) + 1 for r in rows) + len(row) + 1 > size:
            chunks.append("\n".join([header, *rows]))
            rows = []
        rows.append(row)
    chunks.append("\n".join([header, *rows]))
    return chunks


def chunk_document(doc: ParsedDocument, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Chunk every page of ``doc`` independently, preserving page/label metadata."""
    chunks: list[Chunk] = []
    for page in doc.pages:
        for text in split_text(page.text, chunk_size, overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:{index}",
                    doc_id=doc.doc_id,
                    doc_name=doc.name,
                    text=text,
                    index=index,
                    page=page.number,
                    label=page.label,
                    url=page.url,
                )
            )
    return chunks
