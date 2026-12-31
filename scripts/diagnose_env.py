"""Find out why the embedding stack fails or hangs. Uses only the standard library.

    python scripts/diagnose_env.py

Shows which interpreter is running, whether packages match requirements.txt and live in
the virtual environment, then imports each library in its own process with a time limit
and prints the stack of whatever hangs. Prints no environment variables or keys.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREFIX = Path(sys.prefix).resolve()
STEPS = ["numpy", "scipy.linalg", "sklearn", "torch", "transformers", "sentence_transformers", "faiss"]
MODEL = ("from sentence_transformers import SentenceTransformer; "
         "m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); "
         "assert m.encode(['hello']).shape == (1, 384)")


def check_environment() -> int:
    in_venv = sys.prefix != sys.base_prefix
    print(f"Python      {sys.version.split()[0]} ({sys.platform})\nInterpreter {sys.executable}")
    print(f"Virtualenv  {'yes: ' + sys.prefix if in_venv else 'NO - this is the global Python'}")
    problems = 0
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        print("PROBLEM: use Python 3.10, 3.11 or 3.12")
        problems += 1
    if not in_venv:
        problems += 1
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"([A-Za-z0-9_.-]+)==([\w.]+)", line.split("#")[0].strip())
        if not match:
            continue
        name, wanted = match.groups()
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            print(f"PROBLEM: {name} is not installed (need {wanted})")
            problems += 1
            continue
        notes = []
        if dist.version.split("+")[0] != wanted:
            notes.append(f"need {wanted}")
        if in_venv and PREFIX not in Path(str(dist.locate_file(""))).resolve().parents:
            notes.append("installed OUTSIDE the virtualenv")
        problems += bool(notes)
        print(f"  {name:24s}{dist.version:12s}{'; '.join(notes) or 'ok'}")
    return problems


def run_step(label: str, code: str, limit: int) -> bool:
    program = f"import faulthandler; faulthandler.dump_traceback_later({limit}, exit=True); {code}"
    start = time.monotonic()
    try:
        done = subprocess.run([sys.executable, "-c", program], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, errors="replace", timeout=limit + 30)
        failed, output = done.returncode != 0, done.stderr
    except subprocess.TimeoutExpired:
        failed, output = True, "no response; the process was stopped"
    took = time.monotonic() - start
    print(f"{'FAIL' if failed else 'ok  '}  {label}  ({took:.1f}s)", flush=True)
    if failed:
        print("\n".join(output.strip().splitlines()[-30:]))
    return not failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeout", type=int, default=300, help="seconds allowed for each step")
    ap.add_argument("--skip-model", action="store_true", help="do not load (or download) MiniLM")
    args = ap.parse_args()
    problems = check_environment()
    print("\nImporting one library at a time (a first import can be slow while antivirus scans new files):")
    steps = [(name, f"import {name}") for name in STEPS]
    if not args.skip_model:
        steps.append(("load all-MiniLM-L6-v2 and embed", MODEL))
    for label, code in steps:
        if not run_step(label, code, args.timeout):
            print("\nStopped at the first failure. Send this whole output for diagnosis.")
            return 1
    print(f"\nAll steps passed{f', but {problems} environment problem(s) are listed above' if problems else ''}.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
