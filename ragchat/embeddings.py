"""Embedding backends behind one tiny interface.

* :class:`HuggingFaceEmbedder` - the production model (MiniLM via sentence-transformers).
* :class:`HashingEmbedder`     - deterministic, dependency-free, *lexical* embedder
  used for tests, offline evaluation and demos without a model download. It is
  NOT semantic; reported numbers using it are labelled as such.

All vectors are float32 and L2-normalised, so inner product == cosine similarity.
"""

from __future__ import annotations

import logging
import threading
import zlib
from typing import Protocol, Sequence

import numpy as np

from .config import Settings
from .errors import EmbeddingError
from .textutil import tokenize

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    default_min_score: float  # sensible relevance threshold for this model's cosine scale

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class HuggingFaceEmbedder:
    """``sentence-transformers`` model (lazy import, thread-safe, batched)."""

    default_min_score = 0.25  # heuristic for MiniLM-L6; tune with ``python -m evaluation.run_eval --sweep``

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        self.name = model_name
        self._device = device
        self._batch = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _encode(self, texts: list[str]) -> np.ndarray:
        try:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model %s", self.name)
                    self._model = SentenceTransformer(self.name, device=self._device)
                vectors = self._model.encode(texts, batch_size=self._batch, show_progress_bar=False,
                                             convert_to_numpy=True, normalize_embeddings=True)
        except Exception as exc:  # download, disk and torch errors have no common base
            logger.exception("Embedding failed")
            raise EmbeddingError(
                "The embedding model failed. On first use it must be downloaded, so check your connection."
            ) from exc
        return _normalise(vectors)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


class HashingEmbedder:
    """Hashed bag of unigrams + bigrams. Deterministic (uses CRC32, not ``hash``)."""

    name = "hashing"
    default_min_score = 0.15

    def __init__(self, dim: int = 4096):  # wide enough that hash collisions are rare
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        tokens = tokenize(text, drop_stopwords=True)
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in tokens:
            vec[zlib.crc32(tok.encode()) % self.dim] += 1.0
        for a, b in zip(tokens, tokens[1:]):
            vec[zlib.crc32(f"{a} {b}".encode()) % self.dim] += 0.5
        return np.sqrt(vec)  # sub-linear term frequency

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vector(text))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    return HuggingFaceEmbedder(settings.embedding_model)
