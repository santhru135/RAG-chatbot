import unittest

from ragchat.chunking import chunk_document, split_text
from ragchat.models import Page, ParsedDocument


class SplitTextTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(split_text("Hello world.", 100, 10), ["Hello world."])

    def test_empty_and_whitespace(self):
        self.assertEqual(split_text("", 100, 10), [])
        self.assertEqual(split_text("   \n\n  ", 100, 10), [])

    def test_chunks_respect_size_limit(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(200))
        for size in (100, 250, 800):
            chunks = split_text(text, size, size // 8)
            self.assertTrue(all(len(c) <= size for c in chunks), size)

    def test_no_content_lost(self):
        words = [f"w{i}" for i in range(500)]
        chunks = split_text(" ".join(words), 120, 20)
        seen = set(" ".join(chunks).split())
        self.assertEqual(seen, set(words))

    def test_overlap_repeats_tail_of_previous_chunk(self):
        text = "\n".join(f"line {i:03d} with some padding text" for i in range(60))
        chunks = split_text(text, 200, 60)
        self.assertGreater(len(chunks), 2)
        for a, b in zip(chunks, chunks[1:]):
            last_line = a.split("\n")[-1]
            self.assertIn(last_line, b)

    def test_prefers_paragraph_boundaries(self):
        p1, p2 = "A" * 50 + " first paragraph.", "B" * 50 + " second paragraph."
        chunks = split_text(p1 + "\n\n" + p2, 90, 0)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("A"))
        self.assertTrue(chunks[1].startswith("B"))

    def test_single_giant_token_is_hard_split(self):
        chunks = split_text("x" * 1000, 300, 0)
        self.assertTrue(all(len(c) <= 300 for c in chunks))
        self.assertEqual(sum(len(c) for c in chunks), 1000)

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            split_text("abc", 0, 0)
        with self.assertRaises(ValueError):
            split_text("abc", 10, 10)


class ChunkDocumentTests(unittest.TestCase):
    def test_chunks_never_cross_pages_and_keep_metadata(self):
        doc = ParsedDocument(
            name="d.pdf", doc_id="abc123", kind="pdf", size_bytes=1,
            pages=[Page(text="Alpha. " * 100, number=1), Page(text="Beta. " * 100, number=2)],
        )
        chunks = chunk_document(doc, 200, 20)
        self.assertGreater(len(chunks), 2)
        for c in chunks:
            self.assertEqual(c.page, 1 if "Alpha" in c.text else 2)
            self.assertNotIn("Beta", c.text) if c.page == 1 else self.assertNotIn("Alpha", c.text)
        self.assertEqual([c.index for c in chunks], list(range(len(chunks))))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        self.assertEqual(chunks[0].locator, "page 1")

    def test_label_used_as_locator_for_non_paged_docs(self):
        doc = ParsedDocument("s.csv", "id1", "csv", 1, [Page("region: A | units: 5", label="rows 1-3")])
        c = chunk_document(doc)[0]
        self.assertEqual(c.locator, "rows 1-3")
        self.assertTrue(c.search_text.startswith("rows 1-3"))


if __name__ == "__main__":
    unittest.main()
