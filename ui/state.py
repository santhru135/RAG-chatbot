"""Session state and shared (cached) resources for the Streamlit app."""

from __future__ import annotations

import re
import secrets
from pathlib import Path

import streamlit as st

from ragchat.config import Settings
from ragchat.embeddings import Embedder, build_embedder
from ragchat.llm import build_llm
from ragchat.pipeline import AskOptions, RAGPipeline


@st.cache_resource(show_spinner=False)
def get_settings() -> Settings:
    return Settings.from_env()


@st.cache_resource(show_spinner=False)
def get_embedder() -> Embedder:
    """One embedding model per server process, shared by all sessions (lazy-loaded)."""
    return build_embedder(get_settings())


_WORKSPACE = re.compile(r"[A-Za-z0-9_-]{20,64}")


def workspace_dir(settings: Settings) -> Path | None:
    """Folder for this browser's saved knowledge base, keyed by an unguessable ``?kb=`` token.

    This is a capability link, NOT authentication: whoever has the URL can open it.
    """
    if not settings.persist:
        return None
    token = st.query_params.get("kb", "")
    if not _WORKSPACE.fullmatch(token):  # also blocks path traversal
        token = secrets.token_urlsafe(24)
        st.query_params["kb"] = token
    return Path(settings.data_dir) / token


def init_state() -> RAGPipeline:
    """Create per-session state on first run; return this session's pipeline."""
    ss = st.session_state
    ss.setdefault("messages", [])  # list[ragchat.models.Message]
    ss.setdefault("handled_files", {})  # uploader file id -> file name (never re-processed)
    ss.setdefault("ingest_errors", {})  # file name -> message
    ss.setdefault("questions_asked", 0)
    ss.setdefault("pending_question", None)
    ss.setdefault("llm_key", "")
    folder = workspace_dir(get_settings())
    if "pipeline" not in ss:
        settings = get_settings()
        ss.pipeline = RAGPipeline(settings, get_embedder(), build_llm(settings, None), folder)
    return ss.pipeline


def sync_llm(pipeline: RAGPipeline, settings: Settings, user_key: str | None) -> None:
    """(Re)build the LLM only when the key the user typed changes."""
    key = (user_key or "").strip()
    if key != st.session_state.llm_key or (pipeline.llm is None and settings.nvidia_api_key and not key):
        pipeline.llm = build_llm(settings, key or None)
        st.session_state.llm_key = key


def current_options(settings: Settings) -> AskOptions:
    ss = st.session_state
    return AskOptions(
        top_k=int(ss.get("opt_top_k", settings.top_k)),
        strict=bool(ss.get("opt_strict", True)),
        use_memory=bool(ss.get("opt_memory", True)),
        min_dense=ss.get("opt_min_dense"),
        doc_ids=tuple(ss.get("opt_docs") or ()) or None,
    )
