"""Small, dependency-free helpers for handling untrusted text safely."""

from __future__ import annotations

import html
import os
import re

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def escape_html(value: object) -> str:
    """Escape text for safe interpolation into HTML (filenames, snippets, ...)."""
    return html.escape(str(value), quote=True)


def safe_filename(name: str, max_len: int = 120) -> str:
    """Return a display-safe file name: no directories, no control characters."""
    base = os.path.basename(name.replace("\\", "/"))
    base = _CONTROL.sub("", base).strip()
    if len(base) > max_len:
        stem, dot, ext = base.rpartition(".")
        keep = max_len - len(ext) - 1 if dot else max_len
        base = (stem[:keep] + "." + ext) if dot else base[:max_len]
    return base or "document"


def clean_text(text: str) -> str:
    """Normalise extracted text: drop NULs/control chars, collapse blank runs."""
    text = text.replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
