"""Sidebar: branding, API key, upload, document manager, settings, actions."""

from __future__ import annotations

import logging

import streamlit as st

from ragchat.config import Settings
from ragchat.embeddings import Embedder
from ragchat.errors import RagChatError
from ragchat.pipeline import RAGPipeline
from ragchat.ingestion import SUPPORTED_EXTENSIONS, FirecrawlClient

from . import html as H
from .samples import sample_files
from .state import sync_llm

logger = logging.getLogger(__name__)


def _label(text: str) -> None:
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def _file_id(f) -> str:
    return getattr(f, "file_id", None) or f"{f.name}:{f.size}"


def _record_error(name: str, message: str) -> None:
    st.session_state.ingest_errors[name] = message


def _add(pipeline: RAGPipeline, name: str, data: bytes) -> None:
    """Index one file; failures become visible messages, never crashes or retry-loops."""
    try:
        with st.spinner(f"Indexing {name} (the first run downloads the embedding model)…"):
            info, is_new = pipeline.add_file(name, data)
        st.session_state.ingest_errors.pop(name, None)
        st.toast(f"{'Indexed' if is_new else 'Already loaded'}: {info.name}", icon="✅" if is_new else "ℹ️")
    except RagChatError as exc:
        _record_error(name, exc.user_message)
    except Exception:  # noqa: BLE001 - last-resort guard; details go to the log, not the user
        logger.exception("Unexpected error while indexing a file")
        _record_error(name, "Unexpected error while processing this file.")


def _ingest_uploads(pipeline: RAGPipeline, files) -> None:
    handled = st.session_state.handled_files
    for f in files or []:
        fid = _file_id(f)
        if fid in handled:  # processed (or failed) before: never retry automatically
            continue
        handled[fid] = f.name
        _add(pipeline, f.name, f.getvalue())


def _load_samples(pipeline: RAGPipeline) -> None:
    for path in sample_files():
        _add(pipeline, path.name, path.read_bytes())


def _website_section(pipeline: RAGPipeline, settings: Settings) -> None:
    ss = st.session_state
    _label("🌐 Add a website")
    url = st.text_input("Website URL", placeholder="https://example.com/docs", key="url_input",
                        label_visibility="collapsed")
    with st.expander("Crawl options"):
        pages = st.number_input("Maximum pages", 1, settings.crawl_max_pages, settings.crawl_max_pages, key="opt_pages")
        depth = st.number_input("Link depth", 0, settings.crawl_max_depth, settings.crawl_max_depth, key="opt_depth")
        user_key = st.text_input("Firecrawl API key", type="password", key="fc_key_input", placeholder="fc-…")
        st.caption("Pages are fetched by Firecrawl and use its credits. Only crawl sites you are allowed to.")
    if not st.button("🕸️  Crawl and index", key="crawl", use_container_width=True):
        return
    key = (user_key or "").strip() or settings.firecrawl_api_key
    if not key:
        st.error("A Firecrawl API key is required. Add it under Crawl options or set FIRECRAWL_API_KEY.")
        return
    client = FirecrawlClient(key, settings.firecrawl_base_url, settings.crawl_timeout)
    with st.status("Crawling website…", expanded=True) as status:
        try:
            info, is_new = pipeline.add_url(url, client, int(pages), int(depth),
                                            progress=lambda text: status.update(label=text))
        except RagChatError as exc:
            status.update(label=exc.user_message, state="error")
        except Exception:  # noqa: BLE001 - details go to the log, not the user
            logger.exception("Unexpected error while crawling")
            status.update(label="Unexpected error while processing this website.", state="error")
        else:
            verb = "Indexed" if is_new else "Refreshed"
            status.update(label=f"{verb} {info.n_pages} page(s), {info.n_chunks} chunks", state="complete")
            ss.ingest_errors.pop(url, None)


def _remove(doc_id: str) -> None:
    selected = st.session_state.get("opt_docs") or []
    st.session_state.opt_docs = [d for d in selected if d != doc_id]
    try:
        st.session_state.pipeline.remove_document(doc_id)
    except RagChatError as exc:
        _record_error("Knowledge base", exc.user_message)


def render_sidebar(pipeline: RAGPipeline, settings: Settings, embedder: Embedder) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown(H.logo_html(), unsafe_allow_html=True)
        status_slot = st.empty()

        with st.expander("🔑 NVIDIA API key (optional)"):
            st.text_input(
                "NVIDIA API key",
                type="password",
                key="api_key_input",
                placeholder="nvapi-…",
                label_visibility="collapsed",
            )
            st.caption(
                "Paste your own key from build.nvidia.com to get AI-written answers. It is held in server "
                "memory for this session and never written to disk. Without a key the app runs in retrieval-only mode."
            )
        sync_llm(pipeline, settings, ss.get("api_key_input"))

        _label("📂 Upload documents")
        files = st.file_uploader(
            "Upload documents",
            type=list(SUPPORTED_EXTENSIONS),
            accept_multiple_files=True,
            key="uploader",
            label_visibility="collapsed",
        )
        _ingest_uploads(pipeline, files)
        if st.button("✨  Load sample documents", key="load_samples", use_container_width=True):
            _load_samples(pipeline)

        _website_section(pipeline, settings)

        if ss.ingest_errors:
            for name, message in list(ss.ingest_errors.items()):
                st.error(f"{name}: {message}", icon="🚫")
            if st.button("Dismiss messages", key="dismiss_errors", use_container_width=True):
                ss.ingest_errors.clear()
                st.rerun()

        docs = pipeline.documents()
        if docs:
            _label("📑 Knowledge base")
            names = {d.doc_id: d.name for d in docs}
            ss.opt_docs = [d for d in ss.get("opt_docs", []) if d in names]
            st.multiselect("Search only in", list(names), format_func=names.get, key="opt_docs",
                           placeholder="All sources")
            for info in docs:
                card, remove = st.columns([6, 1])
                card.markdown(H.doc_card_html(info), unsafe_allow_html=True)
                remove.button("✕", key=f"rm_{info.doc_id}", help=f"Remove {info.name}",
                              on_click=_remove, args=(info.doc_id,))
                for warning in info.warnings:
                    st.caption(f"⚠️ {warning}")
            st.caption("Removed files stay in the uploader above; re-upload a file to add it again.")
            if pipeline.storage_dir is not None:
                st.caption("💾 Saved on the server. Bookmark this page's address to return to it. "
                           "Anyone with that address can open it.")

        st.caption("🔒 With AI answers on, your question, recent chat and the retrieved passages are sent to "
                   "NVIDIA. Website URLs are sent to Firecrawl. Don't add confidential material.")
        status_slot.markdown(H.status_badge_html(len(docs), pipeline.llm is not None), unsafe_allow_html=True)

        _label("⚙️ Settings")
        with st.expander("Answer settings"):
            st.toggle("Answer only from my documents", value=True, key="opt_strict",
                      help="On: the assistant refuses when the documents don't contain the answer. "
                           "Off: it may add general knowledge, clearly labelled.")
            st.toggle("Remember previous questions", value=True, key="opt_memory",
                      help="Lets you ask follow-ups like 'and what about the Team plan?'.")
            st.slider("Passages per answer (top-k)", 1, 20, settings.top_k, key="opt_top_k")
            default = settings.min_dense_score if settings.min_dense_score is not None else embedder.default_min_score
            st.slider("Relevance threshold", 0.0, 1.0, float(default), 0.01, key="opt_min_dense",
                      help="Higher = stricter. Passages below this similarity (and without strong keyword "
                           "overlap) are ignored.")



def render_actions(pipeline: RAGPipeline) -> None:
    """Chat and knowledge-base actions. Called after any answer, so Export includes it immediately."""
    ss = st.session_state
    docs = pipeline.documents()
    with st.sidebar:
        _label("🧰 Actions")
        if st.button("🗑️  Clear chat", key="clear_chat", use_container_width=True):
            ss.messages = []
            st.rerun()
        if ss.messages:
            st.download_button(
                "⬇️  Export chat (.md)",
                data=H.export_markdown(ss.messages, [d.name for d in docs]),
                file_name="chat-export.md",
                mime="text/markdown",
                key="export_chat",
                use_container_width=True,
            )
        if docs and st.button("♻️  Remove all sources", key="reset_all", use_container_width=True):
            pipeline.reset()
            ss.messages = []
            ss.ingest_errors.clear()
            st.rerun()
