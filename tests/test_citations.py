import unittest

from ragchat.citations import (best_snippet, build_citations, extract_markers,
                               sanitize_markers, strip_images, unsupported_numbers)
from ragchat.models import Chunk, RetrievedChunk


class MarkerTests(unittest.TestCase):
    def test_extract_markers_in_order_without_duplicates(self):
        self.assertEqual(extract_markers("A [2]. B [1][2], C [3, 1]."), [2, 1, 3])

    def test_sanitize_removes_invented_numbers(self):
        out = sanitize_markers("Leave is 25 days [1]. Bonus is large [9].", {1, 2})
        self.assertEqual(out, "Leave is 25 days [1]. Bonus is large.")

    def test_sanitize_filters_inside_a_group(self):
        self.assertEqual(sanitize_markers("Fact [1, 7].", {1}), "Fact [1].")

    def test_sanitize_is_noop_when_everything_valid(self):
        text = "Fact [1] and more [2]."
        self.assertEqual(sanitize_markers(text, {1, 2}), text)

    def test_array_indexing_and_code_are_left_alone(self):
        for text in ("use items[0] here", "use items[12] here", "run `x = a [7]` now", "```\nb [9]\n```"):
            self.assertEqual(sanitize_markers(text, {1}), text)

    def test_images_are_neutralised(self):
        out = strip_images('see ![p](https://evil.example/?q=1) <img src="x">')
        self.assertNotIn("![", out)
        self.assertNotIn("<img", out)


class SnippetTests(unittest.TestCase):
    TEXT = ("Intro sentence about the company. " * 4 + "Annual leave is 25 days per year. " +
            "Closing remarks about unrelated topics. " * 4)

    def test_short_text_returned_whole(self):
        self.assertEqual(best_snippet("Short text.", "anything"), "Short text.")

    def test_snippet_centres_on_relevant_sentence(self):
        snip = best_snippet(self.TEXT, "how many days of annual leave", max_chars=160)
        self.assertIn("25 days", snip)
        self.assertLessEqual(len(snip), 160 + 4)
        self.assertTrue(snip.startswith("…") or snip.endswith("…"))

    def test_giant_single_sentence_truncated_on_word_boundary(self):
        snip = best_snippet("word " * 200, "word", max_chars=50)
        self.assertLessEqual(len(snip), 52)
        self.assertTrue(snip.endswith("…"))

    def test_build_citations_numbering_and_locator(self):
        chunk = Chunk("d:0", "d", "hb.pdf", "Leave is 25 days.", 0, page=2)
        cits = build_citations([RetrievedChunk(chunk, 0.8, 1.0, 1.0, 0.03)], "leave")
        self.assertEqual((cits[0].number, cits[0].doc_name, cits[0].locator), (1, "hb.pdf", "page 2"))


class NumberCheckTests(unittest.TestCase):
    CTX = ["Employees get 25 days of leave and up to 1,000 dollars in expenses (v2.3)."]

    def test_supported_numbers_pass_including_comma_formats(self):
        self.assertEqual(unsupported_numbers("You get 25 days [1] and $1000 [1].", self.CTX), [])

    def test_unsupported_number_detected(self):
        self.assertEqual(unsupported_numbers("You get 30 days of leave [1].", self.CTX), ["30"])

    def test_citation_markers_and_list_numbers_ignored(self):
        self.assertEqual(unsupported_numbers("1. First fact [1]\n2. Second fact [2]", self.CTX), [])

    def test_decimals(self):
        self.assertEqual(unsupported_numbers("Released in v2.3 [1]", self.CTX), [])


if __name__ == "__main__":
    unittest.main()
