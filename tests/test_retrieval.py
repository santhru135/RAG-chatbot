import unittest

import numpy as np

from ragchat.embeddings import HashingEmbedder
from ragchat.models import Chunk, DocumentInfo
from ragchat.retrieval import BM25, RetrievalConfig, Retriever, mmr, reciprocal_rank_fusion
from ragchat.textutil import tokenize
from ragchat.vectorstore import ChunkStore

CORPUS = {
    "leave": ["Employees receive 25 days of paid annual leave each year.",
              "Unused annual leave: up to 5 days may be carried over to next year.",
              "Sick leave is 10 days per year and requires no doctor note for 2 days."],
    "security": ["Passwords must be at least 14 characters long and use multi-factor authentication.",
                 "Report any security incident within 24 hours to the security team."],
    "expenses": ["Meals while travelling are reimbursed up to 60 dollars per day.",
                 "Submit expense reports within 30 days of the purchase date."],
}


def build_store():
    store = ChunkStore(HashingEmbedder(), backend="numpy")
    for doc_id, texts in CORPUS.items():
        chunks = [Chunk(f"{doc_id}:{i}", doc_id, f"{doc_id}.pdf", t, i, page=i + 1) for i, t in enumerate(texts)]
        store.add_document(DocumentInfo(doc_id, f"{doc_id}.pdf", "pdf", 1, len(chunks), len(chunks)), chunks)
    return store


class TextUtilTests(unittest.TestCase):
    def test_stemming_and_stopwords(self):
        self.assertEqual(tokenize("The refunds were processed", drop_stopwords=True), ["refund", "process"])
        self.assertEqual(tokenize("30-day policies"), ["30", "day", "policy"])

    def test_unicode_words_survive(self):
        self.assertIn("சென்னை", tokenize("சென்னை weather"))


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.docs = [tokenize(t) for t in ["apple banana apple", "banana cherry", "dragonfruit durian"]]
        self.bm = BM25(self.docs)

    def test_ranks_matching_doc_first(self):
        s = self.bm.scores(["apple"])
        self.assertEqual(int(np.argmax(s)), 0)
        self.assertEqual(float(s[2]), 0.0)

    def test_rare_terms_weigh_more(self):
        self.assertGreater(self.bm.idf("cherry"), self.bm.idf("banana"))

    def test_coverage_is_idf_weighted_and_penalises_unseen_terms(self):
        full = self.bm.coverage(["banana", "cherry"], 1)
        self.assertAlmostEqual(full, 1.0)
        partial = self.bm.coverage(["banana", "zebra"], 1)  # 'zebra' unseen -> max idf, uncovered
        self.assertLess(partial, 0.5)

    def test_empty_query(self):
        self.assertEqual(self.bm.coverage([], 0), 0.0)


class FusionAndMmrTests(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
        self.assertEqual(max(fused, key=fused.get), 1)  # high in both lists
        self.assertEqual(set(fused), {1, 2, 3, 4})

    def test_mmr_prefers_diverse_second_pick(self):
        v = np.array([[1, 0], [0.99, 0.141], [0, 1]], dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        rel = np.array([1.0, 0.95, 0.7], dtype=np.float32)
        self.assertEqual(mmr(v, rel, 2, lam=0.5), [0, 2])  # skips the near-duplicate
        self.assertEqual(mmr(v, rel, 2, lam=1.0), [0, 1])  # pure relevance keeps it

    def test_mmr_edge_cases(self):
        self.assertEqual(mmr(np.zeros((0, 2)), np.zeros(0), 3), [])
        self.assertEqual(len(mmr(np.eye(2), np.ones(2), 5)), 2)


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.store = build_store()
        self.r = Retriever(self.store, self.store.embedder)
        self.cfg = RetrievalConfig(top_k=3, min_dense=0.15)

    def test_relevant_chunk_ranked_first(self):
        res = self.r.retrieve("How many days of annual leave do employees get?", self.cfg)
        self.assertTrue(res.items)
        self.assertIn("25 days", res.items[0].chunk.text)

    def test_unrelated_question_is_gated_out(self):
        res = self.r.retrieve("What is the capital of France?", self.cfg)
        self.assertEqual(res.items, [])

    def test_term_missing_from_corpus_is_gated_despite_shared_words(self):
        res = self.r.retrieve("Who is the CEO of the company?", self.cfg)
        self.assertEqual(res.items, [])

    def test_hybrid_finds_exact_number_lookup(self):
        res = self.r.retrieve("14 characters", self.cfg)
        self.assertIn("14 characters", res.items[0].chunk.text)

    def test_top_k_respected_and_results_unique(self):
        res = self.r.retrieve("leave days year", RetrievalConfig(top_k=2, min_dense=0.1))
        self.assertLessEqual(len(res.items), 2)
        ids = [i.chunk.chunk_id for i in res.items]
        self.assertEqual(len(ids), len(set(ids)))

    def test_all_modes_work(self):
        for mode in ("hybrid", "dense", "bm25"):
            with self.subTest(mode=mode):
                res = self.r.retrieve("when to submit expense reports", RetrievalConfig(mode=mode, top_k=2, min_dense=0.1))
                self.assertTrue(res.items)
                self.assertEqual(res.items[0].chunk.doc_id, "expenses")

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            RetrievalConfig(mode="magic")

    def test_bm25_cache_invalidated_when_document_removed(self):
        self.assertTrue(self.r.retrieve("security incident", self.cfg).items)
        self.store.remove_document("security")
        res = self.r.retrieve("security incident", self.cfg)
        self.assertTrue(all(i.chunk.doc_id != "security" for i in res.items))

    def test_empty_store_and_blank_query(self):
        empty = Retriever(ChunkStore(HashingEmbedder(), "numpy"), HashingEmbedder())
        self.assertEqual(empty.retrieve("anything", self.cfg).items, [])
        self.assertEqual(self.r.retrieve("   ", self.cfg).items, [])


if __name__ == "__main__":
    unittest.main()


class TokenizerRegressionTests(unittest.TestCase):
    def test_possessive_does_not_create_noise_token(self):
        self.assertEqual(tokenize("doctor's note", drop_stopwords=True), ["doctor", "note"])

    def test_single_digits_are_kept(self):
        self.assertIn("5", tokenize("up to 5 days"))
