import json
import unittest
from unittest import mock

import requests

from ragchat import llm as llm_module
from ragchat.config import Settings
from ragchat.errors import LLMError
from ragchat.llm import NvidiaLLM, build_llm
from ragchat.memory import condense_question, needs_condensing, recent_history
from ragchat.models import Citation, Message
from tests.helpers import ScriptedLLM


class FakeResponse:
    def __init__(self, status=200, tokens=(), content="", broken_after=None):
        self.status_code, self.tokens, self.content, self.broken_after = status, tokens, content, broken_after

    def iter_lines(self):
        for t in self.tokens:
            yield ("data: " + json.dumps({"choices": [{"delta": {"content": t, "reasoning": "hidden"}}]})).encode()
        if self.broken_after:
            raise self.broken_after
        yield b"data: [DONE]"

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeSession:
    def __init__(self, *plan):
        self.plan, self.calls = list(plan), []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        step = self.plan.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class NvidiaLLMTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(llm_module, "_sleep", lambda s: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make(self, *plan, model="nvidia/nemotron-3.5-lightning-30b-a3b"):
        session = FakeSession(*plan)
        return NvidiaLLM(model, "key-123", session=session), session

    def test_stream_request_shape_and_reasoning_ignored(self):
        llm, session = self.make(FakeResponse(tokens=["Hel", "", "lo"]))
        self.assertEqual("".join(llm.stream([("user", "hi")])), "Hello")
        url, kwargs = session.calls[0]
        self.assertTrue(url.endswith("/v1/chat/completions"))
        self.assertEqual(kwargs["json"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(kwargs["timeout"], (10, 60))

    def test_transient_status_and_timeout_are_retried(self):
        llm, session = self.make(FakeResponse(429), requests.Timeout(), FakeResponse(content="ok"))
        self.assertEqual(llm.complete([("user", "x")]), "ok")
        self.assertEqual(len(session.calls), 3)

    def test_retries_exhausted(self):
        llm, session = self.make(*[FakeResponse(503) for _ in range(5)])
        with self.assertRaises(LLMError):
            llm.complete([("user", "x")])
        self.assertEqual(len(session.calls), 3)

    def test_error_after_tokens_is_not_retried(self):
        llm, session = self.make(FakeResponse(tokens=["partial"], broken_after=requests.ConnectionError()))
        with self.assertRaises(LLMError):
            list(llm.stream([("user", "x")]))
        self.assertEqual(len(session.calls), 1)

    def test_auth_and_retired_model_are_not_retried(self):
        for status, words in ((401, "key was rejected"), (410, "retired")):
            llm, session = self.make(FakeResponse(status))
            with self.assertRaises(LLMError) as ctx:
                llm.complete([("user", "x")])
            self.assertIn(words, ctx.exception.user_message)
            self.assertNotIn("key-123", ctx.exception.user_message)
            self.assertEqual(len(session.calls), 1)

    def test_build_llm_requires_a_key(self):
        s = Settings()
        self.assertIsNone(build_llm(s, None))
        self.assertIsNone(build_llm(s, "   "))
        self.assertIsInstance(build_llm(s, "nvapi-xyz"), NvidiaLLM)
        self.assertIsInstance(build_llm(Settings(nvidia_api_key="server-key"), None), NvidiaLLM)


class MemoryTests(unittest.TestCase):
    H = [Message("user", "Tell me about the refund policy"), Message("assistant", "Refunds within 14 days.")]

    def test_no_history_never_condenses(self):
        self.assertFalse(needs_condensing("what about it?", []))

    def test_followup_detection(self):
        self.assertTrue(needs_condensing("And what about the Team plan?", self.H))
        self.assertTrue(needs_condensing("Why?", self.H))
        self.assertTrue(needs_condensing("Can you give more detail about their pricing structure please", self.H))
        self.assertFalse(needs_condensing("What is the maximum number of users on the Enterprise plan?", self.H))

    def test_recent_history_keeps_alternating_pairs(self):
        msgs = [Message(r, f"{r[0]}{i}") for i in range(3) for r in ("user", "assistant")]
        msgs.insert(2, Message("user", "unanswered"))
        self.assertEqual([m.content for m in recent_history(msgs, 2)], ["u1", "a1", "u2", "a2"])
        self.assertEqual(recent_history(msgs, 0), [])

    def test_history_from_removed_document_is_dropped(self):
        cited = [Citation(1, "d", "", "s", 0.5, doc_id="gone")]
        msgs = [Message("user", "q"), Message("assistant", "secret", cited)]
        self.assertEqual(recent_history(msgs, 4, {"other"}), [])
        self.assertEqual(len(recent_history(msgs, 4, {"gone"})), 2)

    def test_condense_cleans_llm_output(self):
        llm = ScriptedLLM(condense='"What is the refund window for the Team plan?"\nExtra explanation')
        self.assertEqual(condense_question(llm, "and for Team?", self.H), "What is the refund window for the Team plan?")

    def test_condense_falls_back_on_empty_or_runaway_output(self):
        for bad in ("", "   ", "x" * 900):
            self.assertEqual(condense_question(ScriptedLLM(condense=bad), "and Team?", self.H), "and Team?")

    def test_condense_falls_back_on_llm_error(self):
        llm = ScriptedLLM(fail_complete=LLMError("down"))
        self.assertEqual(condense_question(llm, "and Team?", self.H), "and Team?")


if __name__ == "__main__":
    unittest.main()
