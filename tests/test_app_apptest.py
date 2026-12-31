"""Drive the real Streamlit app with ``streamlit.testing`` (real FAISS when installed).

The embedder is the offline hashing one, and Firecrawl / NVIDIA are a local stand-in.
``AppTest`` cannot operate the file uploader; ``tests/browser_check.py`` covers that.
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.standin import start_server

ROOT = Path(__file__).resolve().parent.parent
HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None
LEAVE = "How many days of paid annual leave do employees get?"
SITE_URL = "93.184.215.14"  # a public IP literal, so no DNS lookup is needed


@unittest.skipUnless(HAS_STREAMLIT, "streamlit not installed")
class AppTestBase(unittest.TestCase):
    env: dict = {}

    def setUp(self):
        import streamlit as st

        self.server, base = start_server()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.data = tempfile.TemporaryDirectory()
        self.addCleanup(self.data.cleanup)
        env = {"RAGCHAT_EMBEDDER": "hashing", "RAGCHAT_PERSIST": "false", "RAGCHAT_DATA_DIR": self.data.name,
               "RAGCHAT_LLM_BASE_URL": base + "/v1", "RAGCHAT_FIRECRAWL_BASE_URL": base,
               "NVIDIA_API_KEY": "", "FIRECRAWL_API_KEY": "", **self.env}
        patcher = mock.patch.dict(os.environ, env)  # a set (even empty) value also stops .env overriding it
        patcher.start()
        self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        self.at = self.new_app()

    def new_app(self, kb: str | None = None):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        if kb:
            at.query_params["kb"] = kb
        at.run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        return at

    # -- helpers --------------------------------------------------------------
    def click(self, key):
        self.at.button(key=key).click().run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])

    def ask(self, question):
        self.at.chat_input[0].set_value(question).run()
        self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
        return self.at.session_state["messages"][-1]

    def crawl(self, url=SITE_URL, key="fc-test"):
        self.at.text_input(key="url_input").set_value(url)
        self.at.text_input(key="fc_key_input").set_value(key)
        self.click("crawl")

    def names(self):
        return [d.name for d in self.at.session_state["pipeline"].documents()]

    def page_text(self):
        return " ".join(str(m.value) for m in self.at.markdown)

    def keys(self):
        return {b.key for b in self.at.button}


class StartupAndChatTests(AppTestBase):
    def test_startup_shows_sidebar_controls_and_empty_state(self):
        self.assertIn("No documents loaded yet", self.page_text())
        self.assertLessEqual({"load_samples", "crawl", "clear_chat"}, self.keys())
        self.assertNotIn("reset_all", self.keys())
        self.assertEqual(self.at.text_input(key="url_input").value, "")
        self.assertEqual(self.at.number_input(key="opt_pages").value, 10)

    def test_sample_load_lists_documents_and_starter_questions(self):
        self.click("load_samples")
        self.assertEqual(len(self.names()), 4)
        self.assertEqual(len([k for k in self.keys() if str(k).startswith("rm_")]), 4)
        self.assertIn("sugg_0", self.keys())

    def test_starter_question_answers_and_suggestions_disappear(self):
        self.click("load_samples")
        self.click("sugg_0")
        self.assertEqual(len(self.at.chat_message), 2)
        self.assertNotIn("sugg_0", self.keys())

    def test_first_typed_question_hides_suggestions_and_empty_state_immediately(self):
        self.ask(LEAVE)
        self.assertNotIn("No documents loaded yet", self.page_text())

    def test_history_citations_and_export_available_after_first_answer(self):
        self.click("load_samples")
        answer = self.ask(LEAVE)
        self.assertEqual(answer.meta["status"], "extractive")
        self.assertIn("source-card", self.page_text())
        self.assertIn("page 2", self.page_text())
        self.assertEqual(len(self.at.get("download_button")), 1)  # no extra interaction needed
        self.ask("When will API v1 be removed?")
        self.assertEqual(len(self.at.chat_message), 4)

    def test_clear_chat(self):
        self.click("load_samples")
        self.ask(LEAVE)
        self.click("clear_chat")
        self.assertEqual(len(self.at.chat_message), 0)
        self.assertEqual(len(self.names()), 4)

    def test_filter_remove_and_reset(self):
        self.click("load_samples")
        docs = self.at.session_state["pipeline"].documents()
        notes = next(d for d in docs if d.name == "release_notes.md")
        self.at.multiselect(key="opt_docs").select(notes.doc_id).run()
        answer = self.ask("When will API v1 be removed?")
        self.assertEqual({c.doc_name for c in answer.citations}, {"release_notes.md"})
        self.click(f"rm_{notes.doc_id}")
        self.assertNotIn("release_notes.md", self.names())
        self.assertEqual(self.at.multiselect(key="opt_docs").value, [])
        self.click("reset_all")
        self.assertEqual((self.names(), len(self.at.chat_message)), ([], 0))

    def test_question_limit(self):
        self.at.session_state["questions_asked"] = 100
        self.at.chat_input[0].set_value("hello").run()
        self.assertIn("question limit", self.at.warning[0].value)


class WebsiteAndLLMTests(AppTestBase):
    def test_crawl_index_answer_and_refresh(self):
        self.crawl()
        self.assertEqual(self.names(), [SITE_URL])
        self.assertIn("Indexed 2 page(s)", self.at.status[0].label)
        self.assertIn("1 document", self.page_text())
        self.at.text_input(key="api_key_input").set_value("nv-test").run()
        answer = self.ask("Within how many days are returns accepted?")
        self.assertEqual(answer.meta["status"], "grounded")
        self.assertIn('href="https://shop.example.com/returns"', self.page_text())
        self.crawl()
        self.assertIn("Refreshed", self.at.status[0].label)
        self.assertEqual(len(self.names()), 1)

    def test_crawl_errors_are_visible(self):
        self.crawl(key="")
        self.assertIn("Firecrawl API key is required", self.at.error[0].value)
        self.crawl(url="http://localhost")
        self.assertIn("not allowed", self.at.status[0].label)
        self.assertEqual(self.at.status[0].state, "error")
        self.crawl(key="bad")
        self.assertIn("key was rejected", self.at.status[0].label)

    def test_rejected_llm_key_shows_error_and_app_keeps_working(self):
        self.click("load_samples")
        self.at.text_input(key="api_key_input").set_value("bad").run()
        answer = self.ask(LEAVE)
        self.assertEqual(answer.meta["status"], "error")
        self.assertIn("key was rejected", answer.content)
        self.at.text_input(key="api_key_input").set_value("nv-test").run()
        self.assertEqual(self.ask(LEAVE).meta["status"], "grounded")
        sent = self.server.log[-1][2]["messages"]
        self.assertNotIn("key was rejected", str(sent))  # failed turns stay out of the history


class PersistenceUITests(AppTestBase):
    env = {"RAGCHAT_PERSIST": "true"}

    def test_reload_with_the_same_link_restores_the_knowledge_base(self):
        self.click("load_samples")
        kb = self.at.query_params["kb"]
        kb = kb[0] if isinstance(kb, list) else kb
        self.at = self.new_app(kb)  # a brand-new session, as after a restart
        self.assertEqual(len(self.names()), 4)
        other = self.new_app()
        self.assertEqual(other.session_state["pipeline"].documents(), [])

    def test_malformed_workspace_token_is_replaced(self):
        at = self.new_app("../../etc")
        self.assertNotIn("..", str(at.query_params["kb"]))


class ConfigurationUITests(AppTestBase):
    env = {"RAGCHAT_TOP_K": "lots"}

    def test_bad_configuration_is_reported_not_crashed(self):
        self.assertIn("Configuration error", self.at.error[0].value)


if __name__ == "__main__":
    unittest.main()
