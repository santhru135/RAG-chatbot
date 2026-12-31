"""Turn uploaded bytes into a :class:`ParsedDocument` made of located pages.

Design goals
------------
* **Never trust the browser**: type is decided from the file extension *and* the
  file's magic bytes; size and page limits are enforced here, not in the UI.
* **Keep location information**: PDF page numbers, DOCX section headings and CSV
  row ranges survive into the chunks so answers can cite *where* a fact came from.
* **Fail loudly and specifically**: no bare ``except``; every failure becomes a
  :class:`~ragchat.errors.RagChatError` with a message a user can act on.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import re
import zipfile
from collections import Counter

from ..chunking import split_text
from ..errors import ExtractionError, FileValidationError
from ..models import Page, ParsedDocument
from ..security import clean_text, safe_filename

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: tuple[str, ...] = ("pdf", "docx", "txt", "md", "csv")
_EXT_ALIASES = {"markdown": "md"}
_MIN_PAGE_CHARS = 15  # a PDF page with less text than this is treated as empty/scanned
_MAX_DOCX_UNPACKED = 200 * 1024 * 1024  # guards against decompression bombs
_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


def _extension(name: str) -> str:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return _EXT_ALIASES.get(ext, ext)


def validate_upload(name: str, data: bytes, max_bytes: int) -> str:
    """Validate an upload and return its normalised kind (``pdf``, ``docx``, ...)."""
    ext = _extension(name)
    if ext not in SUPPORTED_EXTENSIONS:
        raise FileValidationError(
            f"'{name}' is not supported. Allowed types: "
            + ", ".join(f".{e}" for e in SUPPORTED_EXTENSIONS)
            + "."
        )
    if not data:
        raise FileValidationError(f"'{name}' is empty.")
    if len(data) > max_bytes:
        raise FileValidationError(
            f"'{name}' is {len(data) / 1048576:.1f} MB; the limit is {max_bytes // 1048576} MB."
        )
    if ext == "pdf" and b"%PDF" not in data[:1024]:
        raise FileValidationError(f"'{name}' does not look like a valid PDF file.")
    if ext == "docx" and not data.startswith(b"PK"):
        raise FileValidationError(f"'{name}' does not look like a valid .docx file.")
    if ext in ("txt", "md", "csv") and _looks_binary(data):
        raise FileValidationError(f"'{name}' looks like a binary file, not text.")
    return ext


def _looks_binary(data: bytes) -> bool:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16 text is full of NUL bytes
        return False
    sample = data[:4096]
    control = sum(b < 32 and b not in (9, 10, 12, 13, 27) for b in sample)
    return b"\x00" in sample or control > len(sample) * 0.05


def _decode(data: bytes) -> str:
    # UTF-16 with a byte-order mark: what Windows PowerShell 5 and Notepad "Unicode" write
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for enc in _ENCODINGS:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")  # unreachable: latin-1 never fails


# --------------------------------------------------------------------------- PDF
def _load_pdf(data: bytes, name: str, max_pages: int) -> tuple[list[Page], list[str]]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise FileValidationError(f"'{name}' is password-protected and cannot be read.")
        total = len(reader.pages)
        if total > max_pages:
            raise FileValidationError(
                f"'{name}' has {total} pages; the limit is {max_pages} pages per file."
            )
        pages: list[Page] = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)  # re-join hyphenated line breaks
            text = clean_text(text)
            pages.append(Page(text=text, number=number))
        pages = _strip_repeated_lines(pages)
        empty = [p.number for p in pages if len(p.text) < _MIN_PAGE_CHARS]
        pages = [p for p in pages if len(p.text) >= _MIN_PAGE_CHARS]
    except FileValidationError:
        raise
    except (PyPdfError, ValueError, KeyError, OSError, NotImplementedError) as exc:
        logger.warning("PDF parse failure for %s: %s", type(exc).__name__, exc)
        raise FileValidationError(f"'{name}' could not be read as a PDF (it may be corrupt).") from exc

    warnings: list[str] = []
    if empty:
        shown = ", ".join(map(str, empty[:10])) + ("…" if len(empty) > 10 else "")
        warnings.append(
            f"{len(empty)} page(s) had no extractable text and were skipped (pages {shown}). "
            "Scanned/image-only pages need OCR, which is not supported."
        )
    return pages, warnings


def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())  # "Page 3 of 9" == "Page 4 of 9"


def _strip_repeated_lines(pages: list[Page]) -> list[Page]:
    """Remove running headers/footers: the same first or last line on most pages."""
    if len(pages) < 3:
        return pages
    tops: Counter[str] = Counter()
    bottoms: Counter[str] = Counter()
    for page in pages:
        lines = page.text.split("\n")
        if len(lines) > 1:
            tops[_line_key(lines[0])] += 1
            bottoms[_line_key(lines[-1])] += 1
    need = max(3, int(len(pages) * 0.6 + 0.999))
    head = {k for k, n in tops.items() if n >= need}
    foot = {k for k, n in bottoms.items() if n >= need}
    out: list[Page] = []
    for page in pages:
        lines = page.text.split("\n")
        if len(lines) > 1 and _line_key(lines[0]) in head:
            lines = lines[1:]
        if lines and _line_key(lines[-1]) in foot:
            lines = lines[:-1]
        out.append(Page(text="\n".join(lines).strip(), number=page.number))
    return out


# -------------------------------------------------------------------------- DOCX
def _load_docx(data: bytes, name: str) -> tuple[list[Page], list[str]]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > _MAX_DOCX_UNPACKED:
                raise FileValidationError(f"'{name}' expands to an unreasonably large size.")
        document = docx.Document(io.BytesIO(data))
    except FileValidationError:
        raise
    except Exception as exc:  # python-docx raises many unrelated types for corrupt zips
        logger.warning("DOCX parse failure: %s", type(exc).__name__)
        raise FileValidationError(f"'{name}' could not be read as a Word document.") from exc

    sections: list[tuple[str, list[str]]] = [("", [])]
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            try:
                style = (para.style.name or "") if para.style is not None else ""
            except (KeyError, AttributeError):
                style = ""
            if style.startswith("Heading") or style == "Title":
                sections.append((f"Section: {text[:80]}", [text]))
            else:
                sections[-1][1].append(text)
        elif tag == "tbl":
            table = Table(child, document)
            for row in table.rows:
                seen: list[object] = []
                cells: list[str] = []
                for cell in row.cells:
                    if any(cell._tc is s for s in seen):  # merged cells repeat; skip repeats
                        continue
                    seen.append(cell._tc)
                    value = cell.text.strip().replace("\n", " ")
                    if value:
                        cells.append(value)
                if cells:
                    sections[-1][1].append(" | ".join(cells))

    pages = [
        Page(text=clean_text("\n".join(lines)), label=label)
        for label, lines in sections
        if lines and clean_text("\n".join(lines))
    ]
    return pages, []


# ----------------------------------------------------------------- TXT / Markdown
_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$")


def _load_text(data: bytes, kind: str) -> tuple[list[Page], list[str]]:
    text = clean_text(_decode(data))
    if kind != "md":
        return ([Page(text=text)] if text else []), []
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.split("\n"):
        match = _MD_HEADING.match(line)
        if match:
            sections.append((f"Section: {match.group(1)[:80]}", [line]))
        else:
            sections[-1][1].append(line)
    pages = [
        Page(text=clean_text("\n".join(lines)), label=label)
        for label, lines in sections
        if clean_text("\n".join(lines))
    ]
    return pages, []


# --------------------------------------------------------------------------- CSV
def _read_csv(text: str, name: str) -> tuple[list[str], list[list[str]], int]:
    """Return ``(columns, rows, irregular_row_count)``. No value is ever dropped or shifted."""
    csv.field_size_limit(10_000_000)

    def reader(delimiter: str):
        return csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, skipinitialspace=True)

    try:
        # the delimiter that splits the header row into the most fields
        delimiter = max(",;\t|", key=lambda d: len(next(reader(d), [])))
        table = [row for row in reader(delimiter) if any(cell.strip() for cell in row)]
    except csv.Error as exc:
        raise FileValidationError(f"'{name}' could not be parsed as CSV.") from exc
    if not table:
        return [], [], 0
    header, rows = table[0], table[1:]
    width = max([len(header), *map(len, rows)])
    columns = [(header[i].strip() if i < len(header) else "") or f"column {i + 1}" for i in range(width)]
    return columns, rows, sum(len(row) != len(header) for row in rows)


def _load_csv(data: bytes, name: str, target_chars: int) -> tuple[list[Page], list[str]]:
    columns, rows, irregular = _read_csv(_decode(data), name)
    if not rows:
        return [], []
    pages: list[Page] = []
    group: list[str] = []
    group_len = 0
    first_row = 1

    def flush(last_row: int) -> None:
        nonlocal group, group_len
        if group:
            label = f"row {first_row}" if first_row == last_row else f"rows {first_row}-{last_row}"
            pages.append(Page(text="\n".join(group), label=label))
        group, group_len = [], 0

    for row_number, values in enumerate(rows, start=1):
        line = " | ".join(f"{c}: {str(v).strip()}" for c, v in zip(columns, values) if str(v).strip())
        if not line:
            continue
        if group and group_len + len(line) + 1 > target_chars:
            flush(row_number - 1)
            first_row = row_number
        elif not group:
            first_row = row_number
        if len(line) > target_chars:  # one huge row: keep its identity on every piece
            flush(row_number - 1)
            first_row = row_number
            for piece in _split_row(line, target_chars):
                group = [piece]
                flush(row_number)
            first_row = row_number + 1
            continue
        group.append(line)
        group_len += len(line) + 1
    flush(len(rows))
    warnings = [f"{irregular} row(s) had a different number of fields than the header. "
                "All values were kept; check those rows."] if irregular else []
    return pages, warnings


def _split_row(line: str, size: int) -> list[str]:
    """Split a long CSV row; each piece repeats the first ``column: value`` and its own column name."""
    fields = line.split(" | ")
    key = fields[0][:80]
    pieces = [key]
    for item in fields[1:]:
        name, sep, value = item.partition(": ")
        room = max(100, size - len(key) - len(name) - 8)
        for part in split_text(value, room, 0) if sep else [item]:
            text = f"{name}: {part}" if sep else part
            if len(pieces[-1]) + len(text) + 3 <= size:
                pieces[-1] += f" | {text}"
            else:
                pieces.append(f"{key} | {text}")
    return pieces


# ---------------------------------------------------------------------- Dispatcher
def load_document(
    name: str,
    data: bytes,
    *,
    max_bytes: int = 20 * 1024 * 1024,
    max_pdf_pages: int = 300,
    csv_target_chars: int = 800,
) -> ParsedDocument:
    """Validate and parse an upload.

    Raises :class:`FileValidationError` for bad input and :class:`ExtractionError`
    when the file is valid but has no usable text.
    """
    display_name = safe_filename(name)
    kind = validate_upload(display_name, data, max_bytes)

    if kind == "pdf":
        pages, warnings = _load_pdf(data, display_name, max_pdf_pages)
    elif kind == "docx":
        pages, warnings = _load_docx(data, display_name)
    elif kind == "csv":
        pages, warnings = _load_csv(data, display_name, csv_target_chars)
    else:
        pages, warnings = _load_text(data, kind)

    if not pages:
        if kind == "pdf":
            raise ExtractionError(
                f"No text could be extracted from '{display_name}'. It is probably a scanned "
                "PDF (images of text); OCR is not supported. Try a text-based PDF."
            )
        raise ExtractionError(f"'{display_name}' contains no readable text.")

    return ParsedDocument(
        name=display_name,
        doc_id=hashlib.sha1(data).hexdigest()[:12],
        kind=kind,
        size_bytes=len(data),
        pages=pages,
        warnings=warnings,
    )
