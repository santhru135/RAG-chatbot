"""Main chat area: history, starter questions, streaming answers with citations."""

from __future__ import annotations

import logging

import streamlit as st

from ragchat.citations import strip_images
from ragchat.config import Settings
from ragchat.errors import RagChatError
from ragchat.models import Answer, Citation, Message
from ragchat.pipeline import RAGPipeline

from . import html as H
from .samples import starter_questions
from .state import current_options

logger = logging.getLogger(__name__)

USER_AVATAR = "🧑‍💻"
BOT_AVATAR = "🧿"


def render_details(meta: dict, citations: list[Citation]) -> None:
    """Badge, warnings, sources and timing for one assistant answer."""
    status = meta.get("status", "")
    badge = H.badge_html(status)
    if badge:
        st.markdown(badge, unsafe_allow_html=True)
    if meta.get("warnings"):
        st.markdown(H.warnings_html(meta["warnings"]), unsafe_allow_html=True)
    if H.shows_sources(status, citations):
        cited = meta.get("cited", [])
        with st.expander(f"📚 Sources ({len(cited)} cited · {len(citations)} retrieved)"):
            st.markdown(H.sources_html(citations, cited), unsafe_allow_html=True)
    caption = H.meta_caption_html(meta.get("timings", {}), meta.get("question", ""), meta.get("standalone", ""))
    if caption:
        st.markdown(caption, unsafe_allow_html=True)


def render_history() -> None:
    for m in st.session_state.messages:
        with st.chat_message(m.role, avatar=USER_AVATAR if m.role == "user" else BOT_AVATAR):
            st.markdown(m.content)
            if m.role == "assistant":
                render_details(m.meta, m.citations)


def _set_pending(question: str) -> None:
    st.session_state.pending_question = question


def render_suggestions(pipeline: RAGPipeline) -> None:
    if not pipeline.documents() or st.session_state.messages:
        return
    st.markdown('<div class="section-label">💡 Try asking</div>', unsafe_allow_html=True)
    questions = starter_questions([d.name for d in pipeline.documents()])
    cols = st.columns(2)
    for i, q in enumerate(questions):
        cols[i % 2].button(q, key=f"sugg_{i}", on_click=_set_pending, args=(q,), use_container_width=True)


def handle_question(pipeline: RAGPipeline, settings: Settings, question: str) -> None:
    ss = st.session_state
    if ss.questions_asked >= settings.max_questions_per_session:
        st.warning("This session reached its question limit. Reload the page to start a new session.")
        return
    # context for the LLM = earlier turns that completed normally
    history = [m for m in ss.messages if m.meta.get("status") not in ("error", "no_documents")]
    ss.messages.append(Message("user", question))
    ss.questions_asked += 1
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        slot = st.empty()
        slot.markdown(H.typing_html("Thinking…"), unsafe_allow_html=True)
        answer: Answer | None = None
        text = ""
        try:
            for event in pipeline.ask_stream(question, history, current_options(settings)):
                if event.kind == "status" and not text:
                    slot.markdown(H.typing_html(event.text), unsafe_allow_html=True)
                elif event.kind == "token":
                    text += event.text
                    slot.markdown(strip_images(text) + " ▌")
                elif event.kind == "done":
                    answer = event.answer
        except RagChatError as exc:
            answer = Answer(exc.user_message, "error")
        except Exception:  # noqa: BLE001 - never show a traceback to the user
            logger.exception("Unexpected error while answering")
            answer = Answer("Something went wrong while answering. Please try again.", "error")

        assert answer is not None
        answer.text = strip_images(answer.text)
        slot.markdown(answer.text)
        meta = {
            "status": answer.status,
            "warnings": answer.warnings,
            "cited": answer.cited_numbers,
            "timings": answer.timings,
            "question": question,
            "standalone": answer.standalone_question,
        }
        render_details(meta, answer.citations)
    ss.messages.append(Message("assistant", answer.text, answer.citations, meta))
