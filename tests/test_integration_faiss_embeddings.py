"""Real FAISS and real ``sentence-transformers`` (no fakes of either library).

The embedding model here is a tiny randomly initialised BERT built on the spot, so these
tests prove the loading, batching, normalising, indexing and persistence code against the
real libraries. They say nothing about retrieval quality. Set RAGCHAT_TEST_MINILM=1 to
also run the real all-MiniLM-L6-v2 check (downloads about 90 MB).
"""

import importlib.util
import os
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ragchat.config import ENV_PREFIX, Settings
from ragchat.embeddings import HashingEmbedder, HuggingFaceEmbedder
from ragchat.errors import EmbeddingError
from ragchat.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent
HAS_FAISS = importlib.util.find_spec("faiss") is not None
HAS_ST = importlib.util.find_spec("sentence_transformers") is not None


def tiny_model(folder: str) -> str:
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizer

    words = "[PAD] [UNK] [CLS] [SEP] [MASK] the refund window is 30 days apples boats".split()
    bert = Path(folder) / "bert"
    bert.mkdir()
    (bert / "vocab.txt").write_text("\n".join(words))
    BertModel(BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=64)).save_pretrained(bert)
    BertTokenizer(str(bert / "vocab.txt")).save_pretrained(bert)
    out = str(Path(folder) / "st")
    SentenceTransformer(modules=[models.Transformer(str(bert)), models.Pooling(32)]).save(out)
    return out


@unittest.skipUnless(HAS_FAISS, "faiss-cpu not installed")
class FaissPersistenceTests(unittest.TestCase):
    def pipe(self, folder, embedder=None):
        return RAGPipeline(Settings(), embedder or HashingEmbedder(), None, Path(folder))

    def test_save_reload_remove_with_a_real_faiss_index(self):
        with tempfile.TemporaryDirectory() as folder:
            first = self.pipe(folder)
            a, _ = first.add_file("a.txt", b"The warranty period is 3 years.")
            first.add_file("b.txt", b"The cafeteria opens at eight.")
            again = self.pipe(folder)
            self.assertEqual(type(again.store._index).__name__, "FaissIndex")
            np.testing.assert_allclose(again.store.vectors(), first.store.vectors())
            again.remove_document(a.doc_id)
            self.assertEqual(len(self.pipe(folder).store.vectors()), 1)

    def test_damaged_faiss_file_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as folder:
            self.pipe(folder).add_file("a.txt", b"The warranty period is 3 years.")
            next(Path(folder).glob("index-*.bin")).write_bytes(b"junk")
            self.assertEqual(self.pipe(folder).ask("warranty period?").status, "extractive")


@unittest.skipUnless(HAS_ST and HAS_FAISS, "sentence-transformers / faiss not installed")
class SentenceTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.embedder = HuggingFaceEmbedder(tiny_model(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_vectors_are_normalised_float32(self):
        vectors = self.embedder.embed_documents(["the refund window", "apples boats"])
        self.assertEqual((vectors.shape, vectors.dtype), ((2, 32), np.float32))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
        self.assertEqual(self.embedder.embed_query("refund").shape, (32,))

    def test_index_and_reload_through_the_pipeline(self):
        with tempfile.TemporaryDirectory() as folder:
            pipe = RAGPipeline(Settings(), self.embedder, None, Path(folder))
            pipe.add_file("a.txt", b"the refund window is 30 days")
            again = RAGPipeline(Settings(), self.embedder, None, Path(folder))
            self.assertEqual(again.ask("refund window").citations[0].doc_name, "a.txt")

    def test_missing_model_gives_a_safe_error(self):
        with self.assertRaises(EmbeddingError):
            HuggingFaceEmbedder("/nonexistent/model/path").embed_query("x")


@unittest.skipUnless(HAS_ST and os.environ.get("RAGCHAT_TEST_MINILM") == "1", "set RAGCHAT_TEST_MINILM=1")
class RealMiniLMTests(unittest.TestCase):
    def test_paraphrase_is_closer_than_unrelated_text(self):
        embedder = HuggingFaceEmbedder(Settings().embedding_model)
        vectors = embedder.embed_documents(["Employees get 25 days of vacation.", "The boat is painted blue."])
        self.assertEqual(vectors.shape[1], 384)
        similar, unrelated = vectors @ embedder.embed_query("How much annual leave do staff receive?")
        self.assertGreater(similar, unrelated)


class EnvExampleTests(unittest.TestCase):
    def test_every_setting_is_documented_and_every_documented_name_exists(self):
        source = (ROOT / "ragchat" / "config.py").read_text(encoding="utf-8")
        read = set(re.findall(r'_(?:get|int|float|choice|https)\(\s*env,\s*"([A-Z_]+)"', source))
        documented = set(re.findall(rf"^#? ?{ENV_PREFIX}([A-Z_]+)=",
                                    (ROOT / ".env.example").read_text(encoding="utf-8"), re.M))
        self.assertEqual(read, documented)

    def test_documented_defaults_are_the_real_defaults(self):
        lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        env = dict(line[2:].split("#")[0].strip().split("=", 1) for line in lines if line.startswith("# RAGCHAT_"))
        documented, actual = Settings.from_env(env), Settings()
        self.assertEqual(documented.min_dense_score, HuggingFaceEmbedder.default_min_score)
        for name in vars(actual):
            if name != "min_dense_score":
                self.assertEqual(getattr(documented, name), getattr(actual, name), name)


if __name__ == "__main__":
    unittest.main()
