"""Guards the sample corpus, the evaluation dataset and the harness itself."""

import re
import unittest

from evaluation.run_eval import (build_pipeline, generation_metrics, is_evidence, load_dataset,
                                 retrieval_metrics, variants)
from ragchat.pipeline import AskOptions
from tests.helpers import ScriptedLLM


def echo_first_passage(messages):
    """A fake 'perfect extractive' LLM: answers with the first context passage and cites [1]."""
    user = messages[-1][1]
    match = re.search(r"\[1\] \([^)]*\)\n(.*?)(?:\n\n\[2\]|\n</context>)", user, re.S)
    return (match.group(1) if match else "no passage") + " [1]"


class SampleCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = build_pipeline("hashing")
        cls.data = load_dataset()

    def test_all_sample_formats_load(self):
        kinds = {d.kind for d in self.pipe.documents()}
        self.assertEqual(kinds, {"pdf", "docx", "csv", "md"})

    def test_pdf_facts_are_on_the_expected_pages(self):
        pages = {c.page for c in self.pipe.store.chunks if "25 days of paid annual leave" in " ".join(c.text.split())}
        self.assertEqual(pages, {2})

    def test_every_answerable_question_has_evidence_in_the_corpus(self):
        for item in self.data:
            if item["answerable"]:
                with self.subTest(id=item["id"]):
                    self.assertTrue(any(is_evidence(c, item) for c in self.pipe.store.chunks))

    def test_dataset_shape(self):
        self.assertGreaterEqual(sum(d["answerable"] for d in self.data), 30)
        self.assertGreaterEqual(sum(not d["answerable"] for d in self.data), 5)
        self.assertEqual(len({d["id"] for d in self.data}), len(self.data))

    def test_retrieval_quality_regression_guard(self):
        base = self.pipe.retrieval_config(AskOptions())
        m = retrieval_metrics(self.pipe, self.data, variants(base)["hybrid + MMR (default)"])
        self.assertGreaterEqual(m["hit@5"], 0.80)
        self.assertGreaterEqual(m["mrr"], 0.75)
        self.assertGreaterEqual(m["unanswerable_gated"], 0.25)

    def test_hybrid_is_not_worse_than_either_component(self):
        base = self.pipe.retrieval_config(AskOptions())
        v = variants(base)
        hybrid = retrieval_metrics(self.pipe, self.data, v["hybrid (RRF)"])["hit@5"]
        self.assertGreaterEqual(hybrid, retrieval_metrics(self.pipe, self.data, v["BM25 only"])["hit@5"])
        self.assertGreaterEqual(hybrid, retrieval_metrics(self.pipe, self.data, v["dense only"])["hit@5"] - 1e-9)

    def test_generation_harness_with_scripted_llm(self):
        pipe = build_pipeline("hashing", llm=ScriptedLLM(echo_first_passage))
        m = generation_metrics(pipe, self.data)
        for value in m.values():
            self.assertTrue(0.0 <= value <= 1.0)
        self.assertGreaterEqual(m["keyword_accuracy"], 0.7)
        self.assertGreaterEqual(m["citation_precision"], 0.7)
        self.assertGreaterEqual(m["answers_with_citation"], 0.8)


if __name__ == "__main__":
    unittest.main()
