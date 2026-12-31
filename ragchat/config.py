"""Central configuration, read once from environment variables.

All tunables live here so that nothing is hard-coded in the pipeline. Secrets
(``NVIDIA_API_KEY``) are read from the environment only and are never logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

from .errors import ConfigError

ENV_PREFIX = "RAGCHAT_"


def _get(env: Mapping[str, str], name: str, default: str) -> str:
    value = env.get(ENV_PREFIX + name)
    return default if value is None or value.strip() == "" else value.strip()


def _int(env: Mapping[str, str], name: str, default: int, lo: int, hi: int) -> int:
    raw = _get(env, name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{ENV_PREFIX}{name} must be an integer, got {raw!r}.") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{ENV_PREFIX}{name} must be between {lo} and {hi}, got {value}.")
    return value


def _float(env: Mapping[str, str], name: str, default: float, lo: float, hi: float) -> float:
    raw = _get(env, name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{ENV_PREFIX}{name} must be a number, got {raw!r}.") from exc
    if not lo <= value <= hi:
        raise ConfigError(f"{ENV_PREFIX}{name} must be between {lo} and {hi}, got {value}.")
    return value


def _choice(env: Mapping[str, str], name: str, default: str, choices: tuple[str, ...]) -> str:
    value = _get(env, name, default).lower()
    if value not in choices:
        raise ConfigError(f"{ENV_PREFIX}{name} must be one of {choices}, got {value!r}.")
    return value


def _https(env: Mapping[str, str], name: str, default: str) -> str:
    """API base URLs carry secrets, so plain HTTP is only accepted for localhost."""
    value = _get(env, name, default).rstrip("/")
    if not value.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        raise ConfigError(f"{ENV_PREFIX}{name} must be an https:// URL.")
    return value


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    # --- models / providers -------------------------------------------------
    nvidia_api_key: str | None = None
    llm_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    llm_base_url: str = "https://integrate.api.nvidia.com/v1"
    llm_timeout: int = 60  # seconds of silence before an LLM request is abandoned

    # --- website ingestion ---------------------------------------------------
    firecrawl_api_key: str | None = None
    firecrawl_base_url: str = "https://api.firecrawl.dev"
    crawl_max_pages: int = 10
    crawl_max_depth: int = 2
    crawl_timeout: int = 180

    # --- persistence ---------------------------------------------------------
    persist: bool = True
    data_dir: str = "data"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedder: str = "minilm"  # "minilm" (production) | "hashing" (offline / tests)
    vector_backend: str = "faiss"  # "faiss" | "numpy" (automatic fallback if faiss missing)

    # --- ingestion / chunking ----------------------------------------------
    chunk_size: int = 800  # characters; MiniLM truncates input at 256 tokens (~1000 chars)
    chunk_overlap: int = 120
    max_upload_mb: int = 20
    max_files: int = 10
    max_pdf_pages: int = 300
    max_total_chunks: int = 5000

    # --- retrieval -----------------------------------------------------------
    top_k: int = 5
    candidate_pool: int = 20
    min_dense_score: float | None = None  # None -> embedder-specific default
    min_lexical_coverage: float = 0.6
    mmr_lambda: float = 0.7

    # --- generation / memory -------------------------------------------------
    temperature: float = 0.1
    max_tokens: int = 1024
    history_turns: int = 4
    max_question_chars: int = 2000
    max_questions_per_session: int = 100

    log_level: str = "INFO"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from ``env`` (defaults to ``os.environ``)."""
        env = os.environ if env is None else env
        key = (env.get("NVIDIA_API_KEY") or "").strip() or None
        fc_key = (env.get("FIRECRAWL_API_KEY") or "").strip() or None
        min_dense_raw = _get(env, "MIN_DENSE_SCORE", "")
        chunk_size = _int(env, "CHUNK_SIZE", cls.chunk_size, 200, 4000)
        chunk_overlap = _int(env, "CHUNK_OVERLAP", cls.chunk_overlap, 0, 1000)
        if chunk_overlap >= chunk_size:
            raise ConfigError(
                f"{ENV_PREFIX}CHUNK_OVERLAP ({chunk_overlap}) must be smaller than "
                f"{ENV_PREFIX}CHUNK_SIZE ({chunk_size})."
            )
        top_k = _int(env, "TOP_K", cls.top_k, 1, 20)
        pool = _int(env, "CANDIDATE_POOL", cls.candidate_pool, 1, 200)
        return cls(
            nvidia_api_key=key,
            llm_model=_get(env, "LLM_MODEL", cls.llm_model),
            embedding_model=_get(env, "EMBEDDING_MODEL", cls.embedding_model),
            embedder=_choice(env, "EMBEDDER", cls.embedder, ("minilm", "hashing")),
            vector_backend=_choice(env, "VECTOR_BACKEND", cls.vector_backend, ("faiss", "numpy")),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_upload_mb=_int(env, "MAX_UPLOAD_MB", cls.max_upload_mb, 1, 200),
            max_files=_int(env, "MAX_FILES", cls.max_files, 1, 100),
            max_pdf_pages=_int(env, "MAX_PDF_PAGES", cls.max_pdf_pages, 1, 5000),
            max_total_chunks=_int(env, "MAX_TOTAL_CHUNKS", cls.max_total_chunks, 10, 100000),
            top_k=top_k,
            candidate_pool=max(pool, top_k),
            min_dense_score=_float(env, "MIN_DENSE_SCORE", 0.25, 0.0, 1.0) if min_dense_raw else None,
            firecrawl_api_key=fc_key,
            llm_base_url=_https(env, "LLM_BASE_URL", cls.llm_base_url),
            llm_timeout=_int(env, "LLM_TIMEOUT", cls.llm_timeout, 5, 600),
            firecrawl_base_url=_https(env, "FIRECRAWL_BASE_URL", cls.firecrawl_base_url),
            crawl_max_pages=_int(env, "CRAWL_MAX_PAGES", cls.crawl_max_pages, 1, 100),
            crawl_max_depth=_int(env, "CRAWL_MAX_DEPTH", cls.crawl_max_depth, 0, 5),
            crawl_timeout=_int(env, "CRAWL_TIMEOUT", cls.crawl_timeout, 10, 900),
            persist=_choice(env, "PERSIST", "true", ("true", "false")) == "true",
            data_dir=_get(env, "DATA_DIR", cls.data_dir),
            min_lexical_coverage=_float(
                env, "MIN_LEXICAL_COVERAGE", cls.min_lexical_coverage, 0.0, 1.0
            ),
            mmr_lambda=_float(env, "MMR_LAMBDA", cls.mmr_lambda, 0.0, 1.0),
            temperature=_float(env, "TEMPERATURE", cls.temperature, 0.0, 2.0),
            max_tokens=_int(env, "MAX_TOKENS", cls.max_tokens, 64, 8192),
            history_turns=_int(env, "HISTORY_TURNS", cls.history_turns, 0, 20),
            max_question_chars=_int(env, "MAX_QUESTION_CHARS", cls.max_question_chars, 50, 20000),
            max_questions_per_session=_int(
                env, "MAX_QUESTIONS_PER_SESSION", cls.max_questions_per_session, 1, 100000
            ),
            log_level=_get(env, "LOG_LEVEL", cls.log_level).upper(),
        )
