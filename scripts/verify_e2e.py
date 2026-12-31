"""End-to-end verification with the REAL services: MiniLM, FAISS, NVIDIA NIM and Firecrawl.

    python scripts/verify_e2e.py --url https://your-site.example --url https://second.example \
        --question "What is your refund window?" --expect "30"

Needs NVIDIA_API_KEY; website checks also need FIRECRAWL_API_KEY (environment or .env).
Uses your API quota and crawl credits. Writes verification_report.md. Exit code 0 only if
every check passed and none was skipped.
"""

from __future__ import annotations

import argparse
import faulthandler
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from ragchat.config import Settings  # noqa: E402
from ragchat.embeddings import build_embedder  # noqa: E402
from ragchat.errors import RagChatError  # noqa: E402
from ragchat.ingestion import FirecrawlClient  # noqa: E402
from ragchat.llm import build_llm  # noqa: E402
from ragchat.models import Message  # noqa: E402
from ragchat.pipeline import AskOptions, RAGPipeline  # noqa: E402

RESULTS: list[tuple[str, str, str]] = []
REFUSED = ("no_context", "refused")


def check(name: str, fn) -> None:
    try:
        ok, detail = fn()
        state = "PASS" if ok else "FAIL"
    except Exception as exc:  # noqa: BLE001 - report every failure and carry on
        traceback.print_exc()
        state, detail = "FAIL", f"{type(exc).__name__}: {getattr(exc, 'user_message', '')}"
    RESULTS.append((state, name, detail.replace("\n", " ")[:200]))
    print(f"{state}  {name}  {RESULTS[-1][2]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", action="append", default=[], help="website to crawl (repeatable)")
    ap.add_argument("--question", help="a question about the first website")
    ap.add_argument("--expect", help="text the answer to --question must contain")
    ap.add_argument("--pages", type=int, default=3)
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):  # redirected Windows output is cp1252 and cannot print everything
        stream.reconfigure(errors="replace")
    load_dotenv(ROOT / ".env")
    settings = Settings.from_env()
    llm = build_llm(settings, None)
    if llm is None:
        print("NVIDIA_API_KEY is not set.")
        return 2
    embedder = build_embedder(settings)
    print("Loading the embedding model. The first run downloads it and can take several minutes...", flush=True)
    faulthandler.dump_traceback_later(180)  # if it stalls, show exactly where
    try:
        embedder.embed_query("warm-up")
    except RagChatError as exc:
        print(f"{exc.user_message}\nRun: python scripts/diagnose_env.py")
        return 2
    finally:
        faulthandler.cancel_dump_traceback_later()
    folder = Path(tempfile.mkdtemp()) / "kb"
    pipe = RAGPipeline(settings, embedder, llm, folder)

    samples = sorted((ROOT / "samples").iterdir())

    def ingest():
        for path in samples:
            pipe.add_file(path.name, path.read_bytes())
        _, new = pipe.add_file(samples[0].name, samples[0].read_bytes())
        return len(pipe.documents()) == len(samples) and not new, f"{len(pipe.store)} chunks, duplicate ignored"

    check("Ingest PDF, DOCX, CSV and Markdown with the real embedder", ingest)
    check("FAISS is the index in use", lambda: (type(pipe.store._index).__name__ == "FaissIndex",
                                                type(pipe.store._index).__name__))
    question = "How many days of paid annual leave do full-time employees get?"

    def first():
        a = pipe.ask(question)
        cited = [c for c in a.citations if c.number in a.cited_numbers]
        ok = a.status == "grounded" and "25" in a.text and any(c.locator == "page 2" for c in cited)
        return ok, a.text

    check("Grounded answer citing the handbook, page 2", first)

    def followup():
        history = [Message("user", question), Message("assistant", pipe.ask(question).text)]
        a = pipe.ask("And what about sick leave?", history)
        return a.status == "grounded" and "10" in a.text, f"{a.standalone_question} -> {a.text}"

    check("Follow-up question uses conversation memory", followup)
    for q in ("What is the capital of France?", "Who is the CEO of Northwind Labs?"):
        check(f"Refuses: {q}", lambda q=q: ((a := pipe.ask(q)).status in REFUSED, a.text))
    check("Whole-document summary", lambda: ((a := pipe.ask("Summarize these documents")).status == "grounded", a.text))

    def restart():
        again = RAGPipeline(settings, embedder, llm, folder)
        a = again.ask(question)
        return len(again.store) == len(pipe.store) and "25" in a.text, f"{len(again.store)} chunks reloaded"

    check("Knowledge base survives a restart (FAISS persistence)", restart)

    if not args.url or not settings.firecrawl_api_key:
        RESULTS.append(("SKIP", "Website workflow", "needs --url and FIRECRAWL_API_KEY"))
        print("SKIP  Website workflow (needs --url and FIRECRAWL_API_KEY)")
    else:
        client = FirecrawlClient(settings.firecrawl_api_key, settings.firecrawl_base_url, settings.crawl_timeout)
        sites = []
        for url in args.url:
            def crawl(url=url):
                info, _ = pipe.add_url(url, client, args.pages, 1, progress=print)
                sites.append(info)
                return info.n_chunks > 0, f"{info.n_pages} pages, {info.n_chunks} chunks"

            check(f"Crawl and index {url}", crawl)

        def website_question():
            opts = AskOptions(doc_ids=(sites[0].doc_id,))
            a = pipe.ask(args.question or "Summarize this website", opts=opts)
            urls = [c.url for c in a.citations if c.number in a.cited_numbers]
            ok = a.status == "grounded" and bool(urls) and all(urls)
            if args.expect:
                ok = ok and args.expect.lower() in a.text.lower()
            return ok, f"{a.text} | cited: {urls[:3]}"

        check("Website answer with URL citations", website_question)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rows = "\n".join(f"| {s} | {n} | {d.replace('|', '/')} |" for s, n, d in RESULTS)
    (ROOT / "verification_report.md").write_text(
        f"# Live verification, {stamp}\n\nModel: `{settings.llm_model}`, embeddings: `{embedder.name}`\n\n"
        f"| Result | Check | Detail |\n|---|---|---|\n{rows}\n", encoding="utf-8")
    passed = sum(s == "PASS" for s, _, _ in RESULTS)
    print(f"\n{passed}/{len(RESULTS)} passed; details in verification_report.md")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
