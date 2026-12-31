import unittest

from tests.helpers import make_loaded_pipeline, ScriptedLLM
from ragchat.models import Citation, DocumentInfo, Message
from ui import html as H

EVIL = '<img src=x onerror=alert(1)>"\'<script>alert(2)</script>'


class EscapingTests(unittest.TestCase):
    def assertSafe(self, markup: str):
        self.assertNotIn("<script", markup)
        self.assertNotIn("<img", markup)
        self.assertNotIn("onerror=alert(1)>", markup)

    def test_document_card_escapes_filename(self):
        info = DocumentInfo("id", EVIL, "pdf", 10, 2, 1)
        self.assertSafe(H.doc_card_html(info))
        self.assertIn("&lt;script&gt;", H.doc_card_html(info))

    def test_source_card_escapes_everything_user_controlled(self):
        c = Citation(1, EVIL, EVIL, EVIL, 0.5)
        self.assertSafe(H.source_card_html(c, True))

    def test_warnings_caption_and_typing_are_escaped(self):
        self.assertSafe(H.warnings_html([EVIL]))
        self.assertSafe(H.meta_caption_html({"total": 1.0}, "q", EVIL))
        self.assertSafe(H.typing_html(EVIL))


class RenderingTests(unittest.TestCase):
    def test_format_size(self):
        self.assertEqual(H.format_size(512), "512 B")
        self.assertEqual(H.format_size(2048), "2.0 KB")
        self.assertEqual(H.format_size(5 * 1024 * 1024), "5.0 MB")

    def test_status_badge_states(self):
        self.assertIn("Awaiting", H.status_badge_html(0, False))
        self.assertIn("2 documents", H.status_badge_html(2, True))
        self.assertIn("1 document<", H.status_badge_html(1, True).replace("</span>", "<"))
        self.assertIn("Retrieval-only", H.status_badge_html(1, False))

    def test_every_status_has_a_badge_or_is_intentionally_blank(self):
        for status in ("grounded", "uncited", "refused", "no_context", "general", "extractive", "error"):
            self.assertIn("badge", H.badge_html(status))
        self.assertEqual(H.badge_html("no_documents"), "")

    def test_sources_split_cited_and_other(self):
        cits = [Citation(1, "a.pdf", "page 2", "s1", .5), Citation(2, "b.pdf", "", "s2", .4)]
        out = H.sources_html(cits, [2])
        self.assertLess(out.index("Cited in the answer"), out.index("Other retrieved passages"))
        self.assertIn("source-card cited", out)

    def test_sources_hidden_for_refusals(self):
        cits = [Citation(1, "a.pdf", "", "s", .1)]
        self.assertFalse(H.shows_sources("no_context", cits))
        self.assertTrue(H.shows_sources("grounded", cits))

    def test_meta_caption_shows_rewritten_question_only_when_different(self):
        self.assertIn("Interpreted as", H.meta_caption_html({"total": 1.2}, "and sick leave?", "How many sick leave days?"))
        self.assertNotIn("Interpreted", H.meta_caption_html({"total": 1.2}, "same", "same"))


class ExportTests(unittest.TestCase):
    def test_export_contains_answers_and_citations_from_a_real_pipeline_run(self):
        pipe = make_loaded_pipeline(ScriptedLLM("Employees get 25 days of leave [1]."))
        ans = pipe.ask("How many days of annual leave do employees get?")
        msgs = [Message("user", "How many days of annual leave do employees get?"),
                Message("assistant", ans.text, ans.citations,
                        {"status": ans.status, "cited": ans.cited_numbers})]
        md = H.export_markdown(msgs, ["handbook.pdf"])
        self.assertIn("**Documents:** handbook.pdf", md)
        self.assertIn("### 🧑 How many days", md)
        self.assertIn("- [1] handbook.pdf, page 2", md)


if __name__ == "__main__":
    unittest.main()
