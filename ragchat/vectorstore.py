"""Chunk storage, vector search and on-disk persistence.

``VectorIndex`` is the nearest-neighbour contract. :class:`FaissIndex` (exact
``IndexFlatIP``) is the default and :class:`NumpyIndex` the fallback; both are exact,
and the index is the *only* copy of the vectors. Removing a document rebuilds it.

A saved knowledge base is a folder holding ``manifest.json`` (documents and chunk
text, never pickle) and one index file named after its own SHA-256. The manifest is
replaced atomically, so a crash leaves the previous version readable. If the index
file is missing, damaged or made by another model, it is rebuilt from the chunk text.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from .embeddings import Embedder
from .models import Chunk, DocumentInfo

logger = logging.getLogger(__name__)
_FORMAT = 1
_SAVE_LOCK = threading.Lock()  # Streamlit sessions share one process


def _replace(source: str, target: Path) -> None:
    """``os.replace`` that tolerates Windows briefly locking the target (antivirus, a reader)."""
    for attempt in range(6):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


class VectorIndex(Protocol):
    def add(self, vectors: np.ndarray) -> None: ...

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scores, row_ids)`` sorted by descending score; ``row_ids`` has no -1s."""
        ...

    def vectors(self) -> np.ndarray: ...

    def serialize(self) -> bytes: ...

    def __len__(self) -> int: ...


class NumpyIndex:
    """Exact inner-product search with a matrix multiply."""

    def __init__(self, dim: int):
        self._matrix = np.zeros((0, dim), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        self._matrix = np.vstack([self._matrix, vectors.astype(np.float32)])

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self)
        if n == 0 or k <= 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
        scores = self._matrix @ query.astype(np.float32)
        k = min(k, n)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return scores[top], top.astype(np.int64)

    def vectors(self) -> np.ndarray:
        return self._matrix

    def serialize(self) -> bytes:
        buffer = io.BytesIO()
        np.save(buffer, self._matrix, allow_pickle=False)
        return buffer.getvalue()

    @classmethod
    def deserialize(cls, blob: bytes) -> "NumpyIndex":
        matrix = np.load(io.BytesIO(blob), allow_pickle=False)
        index = cls(matrix.shape[1])
        index.add(matrix)
        return index

    def __len__(self) -> int:
        return self._matrix.shape[0]


class FaissIndex:
    """FAISS ``IndexFlatIP`` (exact inner product == cosine for unit vectors)."""

    def __init__(self, dim: int):
        import faiss  # imported lazily so the package works without faiss installed

        self._index = faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        n = len(self)
        if n == 0 or k <= 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
        scores, ids = self._index.search(
            np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32), min(k, n)
        )
        keep = ids[0] >= 0
        return scores[0][keep], ids[0][keep].astype(np.int64)

    def vectors(self) -> np.ndarray:
        return self._index.reconstruct_n(0, len(self))

    def serialize(self) -> bytes:
        import faiss

        return faiss.serialize_index(self._index).tobytes()

    @classmethod
    def deserialize(cls, blob: bytes) -> "FaissIndex":
        import faiss

        index = cls.__new__(cls)
        index._index = faiss.deserialize_index(np.frombuffer(blob, dtype=np.uint8).copy())
        return index

    def __len__(self) -> int:
        return int(self._index.ntotal)


def make_index(backend: str, dim: int) -> VectorIndex:
    """Create the requested index, falling back to NumPy if FAISS is unavailable."""
    if backend == "faiss":
        try:
            return FaissIndex(dim)
        except ImportError:
            logger.warning("faiss is not installed; falling back to the NumPy index")
    return NumpyIndex(dim)


class ChunkStore:
    """Chunks + documents + vector index, with add/remove/save/load."""

    def __init__(self, embedder: Embedder, backend: str = "faiss"):
        self.embedder = embedder
        self._backend = backend
        self._chunks: list[Chunk] = []
        self._index: VectorIndex | None = None
        self._docs: dict[str, DocumentInfo] = {}
        self.version = 0  # bumped on every mutation; lets caches (BM25) invalidate cheaply

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def documents(self) -> list[DocumentInfo]:
        return list(self._docs.values())

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        return self._docs.get(doc_id)

    def vectors(self) -> np.ndarray:
        return self._index.vectors() if self._index is not None else np.zeros((0, 0), dtype=np.float32)

    def _rebuild(self, vectors: np.ndarray) -> None:
        self._index = None
        if len(vectors):
            self._index = make_index(self._backend, vectors.shape[1])
            self._index.add(vectors)

    def add_document(self, info: DocumentInfo, chunks: list[Chunk], replace: bool = False) -> None:
        """Embed and store one document. Embedding happens first, so a failure changes nothing."""
        if info.doc_id in self._docs and not replace:
            raise ValueError(f"document {info.doc_id} already stored")
        if not chunks:
            raise ValueError("cannot add a document with no chunks")
        vectors = self.embedder.embed_documents([c.search_text for c in chunks])
        if vectors.shape[0] != len(chunks):
            raise RuntimeError("embedder returned a different number of vectors than chunks")
        if info.doc_id in self._docs:
            self.remove_document(info.doc_id)
        if self._index is None:
            self._index = make_index(self._backend, vectors.shape[1])
        self._index.add(vectors)
        self._chunks.extend(chunks)
        self._docs[info.doc_id] = info
        self.version += 1

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        vectors = self.vectors()[keep]
        del self._docs[doc_id]
        self._chunks = [self._chunks[i] for i in keep]
        self._rebuild(vectors)
        self.version += 1
        return True

    def clear(self) -> None:
        self._chunks, self._index = [], None
        self._docs.clear()
        self.version += 1

    def search_dense(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Top-``k`` rows by cosine similarity as ``(row, score)`` pairs."""
        if self._index is None:
            return []
        # Exact search over everything, then order ties by row: FAISS and NumPy break ties differently,
        # and a tie at the k boundary would otherwise give backend-dependent results.
        scores, ids = self._index.search(query_vec, len(self))
        ranked = sorted(zip(ids.tolist(), scores.tolist()), key=lambda pair: (-pair[1], pair[0]))
        return [(int(i), float(s)) for i, s in ranked[:k]]

    def row_vectors(self, rows: list[int]) -> np.ndarray:
        return self.vectors()[rows]

    # ------------------------------------------------------------- persistence
    def save(self, folder: Path) -> None:
        with _SAVE_LOCK:
            self._save(folder)

    def _save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        index_name, digest = "", ""
        if self._index is not None:
            blob = self._index.serialize()
            digest = hashlib.sha256(blob).hexdigest()
            index_name = f"index-{digest[:16]}.bin"
            (folder / index_name).write_bytes(blob)
        manifest = {
            "format": _FORMAT,
            "embedder": self.embedder.name,
            "backend": type(self._index).__name__,
            "index": index_name,
            "sha256": digest,
            "documents": [asdict(d) for d in self._docs.values()],
            "chunks": [asdict(c) for c in self._chunks],
        }
        handle, temp = tempfile.mkstemp(prefix="manifest-", suffix=".tmp", dir=folder)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(manifest, stream)
            _replace(temp, folder / "manifest.json")
        finally:
            Path(temp).unlink(missing_ok=True)  # only left behind if the replace failed
        for old in folder.glob("index-*.bin"):
            if old.name != index_name:
                try:
                    old.unlink(missing_ok=True)
                except OSError:  # a stale file is harmless; the save itself succeeded
                    logger.warning("Could not delete an old index file")

    def load(self, folder: Path) -> bool:
        """Restore a saved knowledge base. Returns False if there is none or it is unreadable."""
        path = folder / "manifest.json"
        if not path.exists():
            return False
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest["format"] != _FORMAT:
                raise ValueError("unknown format")
            docs = [DocumentInfo(**{**d, "warnings": tuple(d["warnings"])}) for d in manifest["documents"]]
            chunks = [Chunk(**c) for c in manifest["chunks"]]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.error("Saved knowledge base is unreadable: %s", type(exc).__name__)
            return False
        index = self._read_index(folder, manifest, len(chunks))
        if index is None and chunks:
            logger.warning("Rebuilding the vector index from saved text")
            index = make_index(self._backend, (v := self.embedder.embed_documents(
                [c.search_text for c in chunks])).shape[1])
            index.add(v)
        self._chunks, self._index = chunks, index
        self._docs = {d.doc_id: d for d in docs}
        self.version += 1
        return True

    def _read_index(self, folder: Path, manifest: dict, rows: int) -> VectorIndex | None:
        if not rows or manifest.get("embedder") != self.embedder.name:
            return None
        try:
            blob = (folder / Path(manifest["index"]).name).read_bytes()
            if hashlib.sha256(blob).hexdigest() != manifest["sha256"]:
                return None
            cls = {"FaissIndex": FaissIndex, "NumpyIndex": NumpyIndex}[manifest["backend"]]
            index = cls.deserialize(blob)
        except (OSError, KeyError, ValueError, RuntimeError, ImportError):
            return None
        return index if len(index) == rows else None
