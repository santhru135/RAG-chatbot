"""Pure HTML/Markdown builders for the UI. No Streamlit import => unit-testable.

SECURITY: every value that can originate from a user (file names, document text,
questions) is passed through ``escape_html`` before it is placed into markup that is
rendered with ``unsafe_allow_html=True``. The original app interpolated raw file names.
"""

from __future__ import annotations

from typing import Sequence

from ragchat.models import Citation, DocumentInfo, Message
from ragchat.security import escape_html as esc

KIND_ICONS = {"pdf": "📕", "docx": "📘", "txt": "📄", "md": "📝", "csv": "📊", "web": "🌐"}

STATUS_BADGES: dict[str, tuple[str, str]] = {
    "grounded": ("badge-ok", "✅ Grounded in your documents"),
    "extractive": ("badge-info", "🔍 Retrieval-only mode"),
    "general": ("badge-warn", "🌐 Includes general knowledge"),
    "uncited": ("badge-warn", "⚠️ No citations: verify"),
    "refused": ("badge-info", "🔎 Not found in your documents"),
    "no_context": ("badge-info", "🔎 Not found in your documents"),
    "error": ("badge-err", "❌ Error"),
}
_NO_SOURCES = {"no_context", "no_documents", "error", "refused"}


def format_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def logo_html() -> str:
    return (
        '<div class="sidebar-logo"><span class="logo-icon">🧿</span>'
        '<p class="logo-title">Document Intelligence AI</p>'
        '<div class="logo-sub">Grounded answers with citations</div></div>'
    )


def status_badge_html(n_docs: int, llm_connected: bool) -> str:
    if n_docs == 0:
        badge = '<span class="status-badge status-idle">⚪ Awaiting documents</span>'
    else:
        label = f"🟢 Ready · {n_docs} document{'s' if n_docs != 1 else ''}"
        badge = f'<span class="status-badge status-ready">{label}</span>'
    mode = "Answers by NVIDIA NIM (Gemma)" if llm_connected else "Retrieval-only mode: add an API key for AI answers"
    return f'<div style="text-align:center;">{badge}</div><div class="mode-line">{esc(mode)}</div>'


def doc_card_html(info: DocumentInfo) -> str:
    icon = KIND_ICONS.get(info.kind, "📄")
    unit = {"pdf": "page", "web": "web page"}.get(info.kind, "section")
    meta = f"{info.n_pages} {unit}{'s' if info.n_pages != 1 else ''} · {info.n_chunks} chunks"
    return (
        '<div class="file-list-item">'
        f'<div class="file-icon">{icon}</div>'
        f'<div class="file-body"><div class="file-name" title="{esc(info.name)}">{esc(info.name)}</div>'
        f'<div class="file-meta">{esc(meta)}</div></div>'
        f'<div class="file-size">{esc(format_size(info.size_bytes))}</div></div>'
    )


def header_html() -> str:
    return (
        '<div class="main-header"><h1>AI Document Assistant</h1>'
        '<div class="subtitle">Hybrid-search RAG  ·  Cited, grounded answers from your documents and websites</div></div>'
    )


def empty_state_html() -> str:
    steps = [
        "<span>Upload documents or add a website URL in the sidebar, or click <b>Load sample documents</b></span>",
        "Wait a moment while they are split, embedded and indexed",
        "Ask questions: every answer comes with citations",
    ]
    items = "".join(
        f'<div class="step"><span class="step-num">{i}</span>{s}</div>' for i, s in enumerate(steps, 1)
    )
    return (
        '<div class="empty-state"><span class="empty-icon">📂</span><h3>No documents loaded yet</h3>'
        "<p>I can answer questions about websites, PDFs, Word documents, Markdown, text files and CSVs, "
        "and show exactly where each answer came from.</p>"
        f'<div class="steps">{items}</div></div>'
    )


def footer_html() -> str:
    return (
        '<div class="app-footer">Built by <strong>Santhru Mohan</strong> · '
        "Powered by Firecrawl, FAISS, MiniLM &amp; NVIDIA NIM</div>"
    )


def typing_html(status: str) -> str:
    return (
        '<div class="typing-indicator"><span class="dot"></span><span class="dot"></span>'
        f'<span class="dot"></span></div><div class="meta-caption">{esc(status)}</div>'
    )


def badge_html(status: str) -> str:
    if status not in STATUS_BADGES:
        return ""
    cls, label = STATUS_BADGES[status]
    return f'<span class="badge {cls}">{label}</span>'


def warnings_html(warnings: Sequence[str]) -> str:
    return "".join(f'<div class="warn-box">⚠️ {esc(w)}</div>' for w in warnings)


def _is_web(url: str) -> bool:
    return url.lower().startswith(("http://", "https://"))


def source_card_html(c: Citation, cited: bool) -> str:
    cls = "cited" if cited else "uncited"
    where = esc(c.locator)
    if _is_web(c.url):
        where = f'<a href="{esc(c.url)}" target="_blank" rel="noopener noreferrer">{where or esc(c.url)} ↗</a>'
    score = f'<span class="source-score">match {c.score:.2f}</span>' if c.score else ""
    return (
        f'<div class="source-card {cls}"><div class="source-head">'
        f'<span class="source-num">[{c.number}]</span>'
        f'<span class="source-doc">📄 {esc(c.doc_name)}</span><span>{where}</span>'
        f'{score}</div>'
        f'<div class="source-snippet">“{esc(c.snippet)}”</div></div>'
    )


def sources_html(citations: Sequence[Citation], cited_numbers: Sequence[int]) -> str:
    cited = [c for c in citations if c.number in cited_numbers]
    others = [c for c in citations if c.number not in cited_numbers]
    out = ""
    if cited:
        out += '<div class="source-group">Cited in the answer</div>'
        out += "".join(source_card_html(c, True) for c in sorted(cited, key=lambda c: c.number))
    if others:
        out += '<div class="source-group">Other retrieved passages</div>'
        out += "".join(source_card_html(c, False) for c in others)
    return out


def shows_sources(status: str, citations: Sequence[Citation]) -> bool:
    return bool(citations) and status not in _NO_SOURCES


def meta_caption_html(timings: dict[str, float], question: str, standalone: str) -> str:
    parts: list[str] = []
    if standalone and standalone.strip() != question.strip():
        parts.append(f"↪ Interpreted as: <em>{esc(standalone)}</em>")
    if "total" in timings:
        detail = ", ".join(f"{k} {v:.2f}s" for k, v in timings.items() if k != "total")
        parts.append(f"⏱ {timings['total']:.1f}s" + (f" ({esc(detail)})" if detail else ""))
    return f'<div class="meta-caption">{" &nbsp;·&nbsp; ".join(parts)}</div>' if parts else ""


def export_markdown(messages: Sequence[Message], doc_names: Sequence[str]) -> str:
    """Plain-Markdown transcript with citations, for the 'Export chat' button."""
    lines = ["# Chat export", ""]
    if doc_names:
        lines += ["**Documents:** " + ", ".join(doc_names), ""]
    for m in messages:
        if m.role == "user":
            lines += [f"### 🧑 {m.content}", ""]
            continue
        lines += [m.content, ""]
        cited = m.meta.get("cited", [])
        used = [c for c in m.citations if c.number in cited]
        if used and shows_sources(m.meta.get("status", ""), m.citations):
            lines.append("**Sources**")
            for c in used:
                where = f", {c.locator}" if c.locator else ""
                if _is_web(c.url):
                    where += f" <{c.url}>"
                lines.append(f"- [{c.number}] {c.doc_name}{where}: “{c.snippet}”")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
