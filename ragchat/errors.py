"""Exception hierarchy.

Every error that can reach the user derives from :class:`RagChatError` and
carries a ``user_message`` that is safe to display (no stack traces, no secrets).
The UI catches ``RagChatError`` and shows ``user_message``; anything else is
logged and replaced by a generic message.
"""

from __future__ import annotations


class RagChatError(Exception):
    """Base class for all expected, user-presentable errors."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


class ConfigError(RagChatError):
    """Invalid or inconsistent configuration (environment variables)."""


class FileValidationError(RagChatError):
    """The uploaded file is unsupported, too large, empty, or corrupt."""


class ExtractionError(RagChatError):
    """The file is valid but contains no extractable text (e.g. a scanned PDF)."""


class LimitExceededError(RagChatError):
    """A configured usage limit (files, chunks, questions) was exceeded."""


class WebIngestionError(RagChatError):
    """A URL was rejected or the website could not be scraped."""


class EmbeddingError(RagChatError):
    """The embedding model could not be loaded or run."""


class LLMError(RagChatError):
    """The language-model call failed (auth, rate limit, network, ...)."""
