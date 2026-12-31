"""Regressions for file-handling, concurrency and console problems (mostly seen on Windows)."""

import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from ragchat import vectorstore
from ragchat.config import Settings
from ragchat.embeddings import HashingEmbedder
from ragchat.errors import FileValidationError
from ragchat.ingestion import load_document
from ragchat.models import Message
from ragchat.pipeline import RAGPipeline
from ragchat.prompts import CITE_REMINDER, build_answer_messages

ROOT = Path(__file__).resolve().parent.parent


class LoaderRobustnessTests(unittest.TestCase):
    def test_utf16_files_are_read(self):
        for name, body in (("a.txt", "Héllo refund window"), ("a.md", "# 東京\nrefund"), ("a.csv", "k,v\nrefund,30\n")):
            with self.subTest(name=name):
                self.assertIn("refund", load_document(name, body.encode("utf-16")).pages[0].text)

    def test_irregular_csv_rows_keep_every_value_in_the_right_column(self):
        doc = load_document("x.csv", b"a,b\n1,2\n3,4,5,6\n7\n")
        text = "\n".join(p.text for p in doc.pages)
        self.assertEqual(text, "a: 1 | b: 2\na: 3 | b: 4 | column 3: 5 | column 4: 6\na: 7")
        self.assertIn("2 row(s)", doc.warnings[0])

    def test_delimiters_quotes_and_huge_cells(self):
        for body in (b'a;b\n1;"x;y"\n', b'a\tb\n1\t"x;y"\n', b'a|b\n1|"x;y"\n'):
            self.assertEqual(load_document("d.csv", body).pages[0].text, "a: 1 | b: x;y")
        big = load_document("big.csv", b"id,notes\n1," + b"word " * 40000 + b"\n")
        self.assertGreater(len(big.pages), 100)

    def test_binary_renamed_to_text_is_rejected(self):
        with self.assertRaises(FileValidationError):
            load_document("image.txt", b"\x89PNG\r\n" + bytes(range(1, 256)) * 4)


class SaveRobustnessTests(unittest.TestCase):
    def pipe(self, folder):
        return RAGPipeline(Settings(vector_backend="numpy", max_files=100), HashingEmbedder(), None, Path(folder))

    def test_concurrent_sessions_saving_one_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            errors = []

            def work(i):
                try:
                    pipe = self.pipe(folder)
                    for j in range(8):
                        pipe.add_file(f"{i}-{j}.txt", f"content {i} {j}".encode())
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc))

            threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertTrue(self.pipe(folder).documents())
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_briefly_locked_manifest_is_retried(self):
        real, calls = vectorstore.os.replace, []

        def flaky(source, target):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("locked")
            real(source, target)

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(vectorstore.os, "replace", flaky):
            self.pipe(folder).add_file("a.txt", b"hello world")
            self.assertEqual(len(calls), 3)


class PromptTests(unittest.TestCase):
    def test_follow_up_asks_for_citations_beside_the_question(self):
        history = [Message("user", "leave?"), Message("assistant", "25 days [1].")]
        messages = build_answer_messages("and sick leave?", "[1] (a.txt)\ntext", history)
        self.assertNotIn("[1]", messages[-2][1])  # stale numbers are still removed
        self.assertTrue(messages[-1][1].endswith(CITE_REMINDER))


class ScriptTests(unittest.TestCase):
    def test_evaluation_prints_on_a_cp1252_console(self):
        done = subprocess.run([sys.executable, "-m", "evaluation.run_eval"], cwd=ROOT, capture_output=True,
                              env={**__import__("os").environ, "PYTHONIOENCODING": "cp1252"}, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-500:])

    def test_diagnostic_reports_a_hang_with_its_stack(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        self.addCleanup(sys.path.remove, str(ROOT / "scripts"))
        import diagnose_env

        with mock.patch("builtins.print") as printed:
            ok = diagnose_env.run_step("sleeper", "import time; time.sleep(30)", 2)
        output = " ".join(str(c.args[0]) for c in printed.call_args_list)
        self.assertFalse(ok)
        self.assertIn("Timeout", output)


if __name__ == "__main__":
    unittest.main()
