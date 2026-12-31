"""Streamlit entry point:  streamlit run app.py

This file only wires things together. All RAG logic lives in the ``ragchat`` package;
all presentation helpers live in ``ui``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from ragchat.errors import ConfigError, RagChatError
from ragchat.logging_config import setup_logging
from ui import html as H
from ui.chat import handle_question, render_history, render_suggestions
from ui.sidebar import render_actions, render_sidebar
from ui.state import get_embedder, get_settings, init_state

CSS_PATH = Path(__file__).resolve().parent / "ui" / "styles.css"


@lru_cache(maxsize=1)
def _css() -> str:
    return CSS_PATH.read_text(encoding="utf-8")


def main() -> None:
    st.set_page_config(page_title="AI Document Assistant", page_icon="🧿", layout="wide",
                       initial_sidebar_state="expanded")
    load_dotenv()  # local development: read NVIDIA_API_KEY etc. from .env
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)

    try:
        settings = get_settings()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc.user_message}")
        st.stop()
    setup_logging(settings.log_level)

    try:
        pipeline = init_state()
    except RagChatError as exc:  # e.g. the saved index must be rebuilt but the model cannot load
        st.error(exc.user_message)
        st.stop()
    render_sidebar(pipeline, settings, get_embedder())

    st.markdown(H.header_html(), unsafe_allow_html=True)
    # read the question first, so the empty state and starter questions are not drawn beneath a new one
    typed = st.chat_input("Ask a question about your documents or websites…")  # pinned to the bottom anyway
    question = st.session_state.pending_question or typed
    st.session_state.pending_question = None
    if not question:
        if not pipeline.documents() and not st.session_state.messages:
            st.markdown(H.empty_state_html(), unsafe_allow_html=True)
        render_suggestions(pipeline)
    render_history()
    if question:
        handle_question(pipeline, settings, question)
    render_actions(pipeline)

    st.markdown(H.footer_html(), unsafe_allow_html=True)


main()
