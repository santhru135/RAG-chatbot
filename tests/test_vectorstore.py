import importlib.util
import unittest

import numpy as np

from ragchat.embeddings import HashingEmbedder
from ragchat.models import Chunk, DocumentInfo
from ragchat.vectorstore import ChunkStore, FaissIndex, NumpyIndex

HAS_FAISS = importlib.util.find_spec("faiss") is not None


def _chunks(doc_id, texts):
    return [Chunk(f"{doc_id}:{i}", doc_id, f"{doc_id}.txt", t, i) for i, t in enumerate(texts)]


def _info(doc_id, n):
    return DocumentInfo(doc_id, f"{doc_id}.txt", "txt", 10, n, 1)


class IndexContract:
    """Behaviour every VectorIndex must satisfy (mixed into concrete TestCases)."""

    def make(self, dim):  # pragma: no cover - overridden
        raise NotImplementedError

    def test_exact_nearest_neighbour_and_ordering(self):
        rng = np.random.default_rng(0)
        vecs = rng.normal(size=(50, 16)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        idx = self.make(16)
        idx.add(vecs)
        q = vecs[7]
        scores, ids = idx.search(q, 5)
        self.assertEqual(int(ids[0]), 7)
        self.assertAlmostEqual(float(scores[0]), 1.0, places=4)
        self.assertTrue(np.all(np.diff(scores) <= 1e-6))
        expected = np.argsort(-(vecs @ q))[:5]
        self.assertEqual(list(ids), list(expected))

    def test_empty_index(self):
        scores, ids = self.make(8).search(np.ones(8, dtype=np.float32), 3)
        self.assertEqual(len(scores), 0)
        self.assertEqual(len(ids), 0)

    def test_k_larger_than_n(self):
        idx = self.make(4)
        idx.add(np.eye(4, dtype=np.float32)[:2])
        _, ids = idx.search(np.array([1, 0, 0, 0], dtype=np.float32), 10)
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(idx), 2)


class NumpyIndexTests(IndexContract, unittest.TestCase):
    def make(self, dim):
        return NumpyIndex(dim)


@unittest.skipUnless(HAS_FAISS, "faiss-cpu not installed (runs in CI / your venv)")
class FaissIndexTests(IndexContract, unittest.TestCase):
    def make(self, dim):
        return FaissIndex(dim)


class ChunkStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = ChunkStore(HashingEmbedder(), backend="numpy")
        self.store.add_document(_info("a", 2), _chunks("a", ["cats purr softly", "dogs bark loudly"]))
        self.store.add_document(_info("b", 2), _chunks("b", ["bananas are yellow fruit", "apples are red fruit"]))

    def test_dense_search_finds_relevant_chunk(self):
        q = self.store.embedder.embed_query("which animal barks")
        row, _ = self.store.search_dense(q, 1)[0]
        self.assertEqual(self.store.chunks[row].text, "dogs bark loudly")

    def test_remove_document_removes_its_chunks_from_search(self):
        self.assertTrue(self.store.remove_document("a"))
        self.assertEqual(len(self.store), 2)
        self.assertEqual([d.doc_id for d in self.store.documents()], ["b"])
        q = self.store.embedder.embed_query("dogs bark")
        for row, _ in self.store.search_dense(q, 5):
            self.assertEqual(self.store.chunks[row].doc_id, "b")

    def test_remove_unknown_and_last_document(self):
        self.assertFalse(self.store.remove_document("zzz"))
        self.store.remove_document("a")
        self.store.remove_document("b")
        self.assertEqual(len(self.store), 0)
        self.assertEqual(self.store.search_dense(np.ones(4096, dtype=np.float32), 3), [])

    def test_duplicate_document_rejected(self):
        with self.assertRaises(ValueError):
            self.store.add_document(_info("a", 1), _chunks("a", ["x"]))

    def test_version_bumps_on_mutation(self):
        v = self.store.version
        self.store.remove_document("a")
        self.assertGreater(self.store.version, v)

    def test_add_after_remove_still_searchable(self):
        self.store.remove_document("a")
        self.store.add_document(_info("c", 1), _chunks("c", ["elephants have trunks"]))
        q = self.store.embedder.embed_query("elephant trunk")
        row, _ = self.store.search_dense(q, 1)[0]
        self.assertEqual(self.store.chunks[row].doc_id, "c")

    @unittest.skipUnless(HAS_FAISS, "faiss-cpu not installed")
    def test_faiss_backend_matches_numpy_backend(self):
        fstore = ChunkStore(HashingEmbedder(), backend="faiss")
        for d in self.store.documents():
            chs = [c for c in self.store.chunks if c.doc_id == d.doc_id]
            fstore.add_document(d, chs)
        q = fstore.embedder.embed_query("red apples")
        self.assertEqual(
            [r for r, _ in fstore.search_dense(q, 3)],
            [r for r, _ in self.store.search_dense(q, 3)],
        )


class HashingEmbedderTests(unittest.TestCase):
    def test_unit_norm_and_determinism(self):
        e = HashingEmbedder()
        v1, v2 = e.embed_query("refund policy"), e.embed_query("refund policy")
        self.assertTrue(np.allclose(v1, v2))
        self.assertAlmostEqual(float(np.linalg.norm(v1)), 1.0, places=5)

    def test_related_text_scores_higher_than_unrelated(self):
        e = HashingEmbedder()
        q = e.embed_query("annual leave days")
        docs = e.embed_documents(["employees get 25 days of annual leave", "the server uses TLS encryption"])
        self.assertGreater(float(docs[0] @ q), float(docs[1] @ q))


if __name__ == "__main__":
    unittest.main()
