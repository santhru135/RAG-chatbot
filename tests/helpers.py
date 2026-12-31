"""Builders for real PDF / DOCX / CSV bytes used across the test-suite."""

from __future__ import annotations

import io


def make_pdf(pages: list[str]) -> bytes:
    """Create a PDF with one text page per entry (blank string -> blank page)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            pdf.drawString(50, y, line)
            y -= 16
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def make_docx(blocks: list[tuple[str, object]]) -> bytes:
    """blocks: ("h", "Heading") | ("p", "paragraph") | ("table", [[cell, ...], ...])"""
    import docx

    document = docx.Document()
    for kind, value in blocks:
        if kind == "h":
            document.add_heading(str(value), level=1)
        elif kind == "p":
            document.add_paragraph(str(value))
        elif kind == "table":
            rows = value  # type: ignore[assignment]
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = str(cell)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def make_csv(rows: list[list[str]]) -> bytes:
    return ("\n".join(",".join(r) for r in rows) + "\n").encode("utf-8")


class ScriptedLLM:
    """Test double for the LLM protocol. Records every call; replies are scripted."""

    def __init__(self, answer="", condense=None, fail_stream=None, fail_complete=None):
        self.answer = answer
        self.condense = condense
        self.fail_stream = fail_stream
        self.fail_complete = fail_complete
        self.stream_calls: list[list[tuple[str, str]]] = []
        self.complete_calls: list[list[tuple[str, str]]] = []

    def stream(self, messages):
        self.stream_calls.append(messages)
        if self.fail_stream:
            raise self.fail_stream
        text = self.answer(messages) if callable(self.answer) else self.answer
        for word in text.split(" "):
            yield word + " "

    def complete(self, messages):
        self.complete_calls.append(messages)
        if self.fail_complete:
            raise self.fail_complete
        return self.condense(messages) if callable(self.condense) else (self.condense or "")


HANDBOOK_PAGES = [
    "Company Overview\nNorthwind Labs builds analytics software for retailers.",
    "Leave Policy\nEmployees receive 25 days of paid annual leave each year.\n"
    "Up to 5 unused days may be carried over to the following year.\n"
    "Sick leave is 10 days per year.",
    "Remote Work\nTeams work hybrid: 3 days in the office, Tuesday to Thursday.\n"
    "Core hours are 10:00 to 16:00 local time.",
    "Expenses\nMeals are reimbursed up to 60 dollars per day while travelling.\n"
    "Expense reports must be submitted within 30 days.",
]


def make_pipeline(llm=None, **settings_kw):
    from ragchat.config import Settings
    from ragchat.embeddings import HashingEmbedder
    from ragchat.pipeline import RAGPipeline

    settings = Settings(embedder="hashing", vector_backend="numpy", **settings_kw)
    pipe = RAGPipeline(settings, HashingEmbedder(), llm)
    return pipe


def make_loaded_pipeline(llm=None, **settings_kw):
    pipe = make_pipeline(llm, **settings_kw)
    pipe.add_file("handbook.pdf", make_pdf(HANDBOOK_PAGES))
    return pipe
