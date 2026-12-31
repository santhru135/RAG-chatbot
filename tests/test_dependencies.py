"""Every third-party import must be declared in the requirements file that installs it."""

import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = {"ragchat", "ui", "tests", "evaluation", "scripts", "app", "diagnose_env"}
DISTRIBUTION = {"docx": "python-docx", "dotenv": "python-dotenv", "faiss": "faiss-cpu",
                "sentence_transformers": "sentence-transformers"}
# imported lazily and deliberately left out of the lightweight CI install
NOT_IN_CI = {"sentence-transformers", "transformers", "torch"}


def declared(filename: str) -> set[str]:
    names: set[str] = set()
    for line in (ROOT / filename).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("-r "):
            names |= declared(line[3:].strip())
        elif line:
            names.add(re.split(r"[<>=!~\[; ]", line)[0].lower())
    return names


def imported(*paths: str) -> set[str]:
    files = [f for p in paths for f in ([ROOT / p] if p.endswith(".py") else (ROOT / p).rglob("*.py"))]
    found: set[str] = set()
    for file in files:
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top not in sys.stdlib_module_names and top not in LOCAL and top != "__future__":
                    found.add(DISTRIBUTION.get(top, top))
    return found


class DeclaredDependencyTests(unittest.TestCase):
    RUNTIME = ("app.py", "ragchat", "ui", "evaluation", "scripts/verify_e2e.py")

    def test_app_and_verification_script(self):
        self.assertEqual(imported(*self.RUNTIME) - declared("requirements.txt"), set())

    def test_ci_install_covers_the_app(self):
        self.assertEqual(imported(*self.RUNTIME) - declared("requirements-ci.txt"), NOT_IN_CI & imported(*self.RUNTIME))

    def test_tests_and_helper_scripts(self):
        missing = imported("tests", "scripts") - declared("requirements-dev.txt")
        self.assertEqual(missing, {"playwright"})  # only tests/browser_check.py
        self.assertIn("playwright", declared("requirements-browser.txt"))


if __name__ == "__main__":
    unittest.main()
