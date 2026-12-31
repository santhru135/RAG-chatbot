"""Sample documents and starter questions shown to first-time visitors."""

from __future__ import annotations

from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"

# starter questions per sample file (all answerable from that file)
SAMPLE_QUESTIONS: dict[str, list[str]] = {
    "Northwind_Employee_Handbook.pdf": [
        "How many days of paid annual leave do employees get?",
        "What are the rules for working from another country?",
    ],
    "Atlas_Analytics_FAQ.docx": ["How much does the Team plan cost per month?"],
    "release_notes.md": ["When will API v1 be removed?"],
    "regional_sales_2026.csv": ["What was the revenue for Atlas Enterprise in APAC in Q3?"],
}
GENERIC_QUESTIONS = [
    "What are the main topics covered in these documents?",
    "Summarize the key points of the first document.",
]


def sample_files() -> list[Path]:
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.is_file()) if SAMPLES_DIR.exists() else []


def starter_questions(doc_names: list[str], limit: int = 4) -> list[str]:
    out: list[str] = []
    for name in doc_names:
        out += SAMPLE_QUESTIONS.get(name, [])
    return (out or GENERIC_QUESTIONS)[:limit]
