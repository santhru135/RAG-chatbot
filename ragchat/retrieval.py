"""Hybrid retrieval: dense + BM25 -> RRF fusion -> relevance gate -> MMR.

Pipeline for one query
----------------------
1. **Dense search** (embedding cosine) gives semantic candidates.
2. **BM25** gives exact-keyword candidates (names, IDs, numbers that embeddings blur).
3. **Reciprocal Rank Fusion** merges the two rankings without having to calibrate
   their incomparable score scales.
4. **Relevance gate**: a candidate survives only if it is semantically close
   (cosine >= ``min_dense``) *or* it covers most of the query's informative
   (high-IDF) terms. If nothing survives, the question is declared *not answerable
   from the documents* and the LLM is never asked to guess.
5. **MMR** (maximal marginal relevance) picks the final ``top_k``, trading a little
   relevance for diversity so the context is not five near-duplicate chunks.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .embeddings import Embedder
from .models import RetrievedChunk
from .textutil import tokenize
from .vectorstore import ChunkStore

MODES = ("hybrid", "dense", "bm25")


# ----------------------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25 over pre-tokenised documents (small corpora: exact, no index needed)."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self._tf = [Counter(d) for d in docs]
        self._dl = np.array([len(d) for d in docs], dtype=np.float32)
        self._avgdl = float(self._dl.mean()) if self.n else 1.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._df = df

    def idf(self, term: str) -> float:
        """Robertson-Sparck-Jones IDF (never negative). Unseen terms get the maximum."""
        df = self._df.get(term, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query_terms: Sequence[str]) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        if not self.n:
            return out
        norm = self.k1 * (1.0 - self.b + self.b * self._dl / max(self._avgdl, 1e-9))
        for term in set(query_terms):
            idf = self.idf(term)
            for row, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if f:
                    out[row] += idf * f * (self.k1 + 1.0) / (f + norm[row])
        return out

    def coverage(self, query_terms: Sequence[str], row: int) -> float:
        """IDF-weighted fraction of the query's terms that appear in document ``row``.

        Rare terms ("ceo") weigh more than ubiquitous ones ("northwind"), and terms
        absent from the whole corpus count fully against the match.
        """
        terms = set(query_terms)
        if not terms:
            return 0.0
        total = sum(self.idf(t) for t in terms)
        if total <= 0:
            return 0.0
        hit = sum(self.idf(t) for t in terms if self._tf[row].get(t, 0))
        return hit / total


# ------------------------------------------------------------------------- Fusion/MMR
def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank(d)), rank starting at 1."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


def mmr(vectors: np.ndarray, relevance: np.ndarray, k: int, lam: float = 0.7) -> list[int]:
    """Maximal Marginal Relevance. Returns indices into ``vectors`` in selection order."""
    m = len(relevance)
    if m == 0 or k <= 0:
        return []
    sim = vectors @ vectors.T
    selected: list[int] = []
    remaining = list(range(m))
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            best = max(
                remaining,
                key=lambda i: lam * relevance[i] - (1.0 - lam) * max(sim[i, j] for j in selected),
            )
        selected.append(best)
        remaining.remove(best)
    return selected


# --------------------------------------------------------------------------- Retriever
@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 5
    pool: int = 20
    mode: str = "hybrid"
    min_dense: float = 0.25
    min_coverage: float = 0.6
    use_mmr: bool = True
    mmr_lambda: float = 0.7

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")


@dataclass
class RetrievalResult:
    items: list[RetrievedChunk] = field(default_factory=list)
    best_dense: float = 0.0
    n_candidates: int = 0
    n_gated: int = 0  # candidates dropped by the relevance gate


class Retriever:
    def __init__(self, store: ChunkStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder
        self._bm25: BM25 | None = None
        self._bm25_version = -1

    def _get_bm25(self) -> BM25:
        if self._bm25 is None or self._bm25_version != self.store.version:
            docs = [tokenize(c.search_text) for c in self.store.chunks]
            self._bm25 = BM25(docs)
            self._bm25_version = self.store.version
        return self._bm25

    def retrieve(self, query: str, cfg: RetrievalConfig, doc_ids: Sequence[str] | None = None) -> RetrievalResult:
        allowed = [i for i, c in enumerate(self.store.chunks) if doc_ids is None or c.doc_id in set(doc_ids)]
        if not allowed or not query.strip():
            return RetrievalResult()
        allowed_set = set(allowed)

        q_vec = self.embedder.embed_query(query)
        # exact flat index: with a filter, rank everything once and keep the allowed rows
        depth = cfg.pool if len(allowed) == len(self.store) else len(self.store)
        hits = [(row, s) for row, s in self.store.search_dense(q_vec, depth) if row in allowed_set]
        dense_ranked = [row for row, _ in hits][: cfg.pool]
        dense_scores = dict(hits)

        q_terms = sorted(set(tokenize(query, drop_stopwords=True)))
        bm25 = self._get_bm25()
        bm_scores = bm25.scores(q_terms)
        bm_ranked = [int(r) for r in np.argsort(-bm_scores, kind="stable")
                     if bm_scores[r] > 0 and int(r) in allowed_set][: cfg.pool]

        rankings = {"hybrid": [dense_ranked, bm_ranked], "dense": [dense_ranked], "bm25": [bm_ranked]}
        fused = reciprocal_rank_fusion(rankings[cfg.mode])
        missing = [row for row in fused if row not in dense_scores]
        if missing:  # keyword-only candidates still need a cosine score for the gate
            for row, score in zip(missing, self.store.row_vectors(missing) @ q_vec):
                dense_scores[row] = float(score)

        scored: list[tuple[int, RetrievedChunk]] = []
        gated = 0
        for row, fscore in fused.items():
            dense = dense_scores[row]
            cov = bm25.coverage(q_terms, row) if bm_scores[row] > 0 else 0.0
            if cfg.mode == "dense":
                relevant = dense >= cfg.min_dense
            elif cfg.mode == "bm25":
                relevant = cov >= cfg.min_coverage
            else:
                relevant = dense >= cfg.min_dense or cov >= cfg.min_coverage
            if not relevant:
                gated += 1
                continue
            scored.append((row, RetrievedChunk(self.store.chunks[row], dense, float(bm_scores[row]), cov, fscore)))

        result = RetrievalResult(best_dense=hits[0][1] if hits else 0.0, n_candidates=len(fused), n_gated=gated)
        if not scored:
            return result

        scored.sort(key=lambda pair: pair[1].fused_score, reverse=True)
        if cfg.use_mmr and len(scored) > cfg.top_k:
            fused_scores = np.array([r.fused_score for _, r in scored], dtype=np.float32)
            # RRF scores sit very close together; stretch them so diversity cannot swamp relevance
            spread = float(fused_scores.max() - fused_scores.min()) or 1.0
            relevance = (fused_scores - fused_scores.min()) / spread
            order = mmr(self.store.row_vectors([row for row, _ in scored]), relevance, cfg.top_k, cfg.mmr_lambda)
            result.items = [scored[i][1] for i in order]
        else:
            result.items = [r for _, r in scored[: cfg.top_k]]
        return result

    def overview(self, doc_ids: Sequence[str] | None, limit: int) -> list[RetrievedChunk]:
        """Passages spread evenly through each document, for whole-document questions."""
        groups: dict[str, list] = {}
        for chunk in self.store.chunks:
            if doc_ids is None or chunk.doc_id in set(doc_ids):
                groups.setdefault(chunk.doc_id, []).append(chunk)
        quota = {d: 0 for d in groups}
        remaining = min(limit, sum(len(g) for g in groups.values()))
        while remaining > 0:
            for d, group in groups.items():
                if remaining and quota[d] < len(group):
                    quota[d] += 1
                    remaining -= 1
        picked = []
        for d, group in groups.items():
            n = quota[d]
            for j in range(n):
                picked.append(group[j * len(group) // n])
        return [RetrievedChunk(c, 0.0, 0.0, 0.0, 0.0) for c in picked]
