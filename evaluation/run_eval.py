"""Offline RAG evaluation harness.

Retrieval metrics (no API key needed)
    hit@k / MRR      - does a retrieved chunk contain the evidence for the question?
    answerable pass  - answerable questions that were NOT wrongly gated out
    unanswerable gate- unanswerable questions correctly rejected by retrieval alone

Generation metrics (``--with-llm``, needs NVIDIA_API_KEY)
    keyword accuracy, citation precision, refusal accuracy, warning rate

Usage
    python -m evaluation.run_eval                      # hashing embedder (offline baseline)
    python -m evaluation.run_eval --embedder minilm    # production embedder (downloads ~90 MB)
    python -m evaluation.run_eval --sweep              # threshold sweep
    python -m evaluation.run_eval --with-llm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from ragchat.config import Settings
from ragchat.embeddings import build_embedder
from ragchat.llm import build_llm
from ragchat.models import Chunk
from ragchat.pipeline import AskOptions, RAGPipeline
from ragchat.retrieval import RetrievalConfig

ROOT = Path(__file__).resolve().parent.parent
DATASET = Path(__file__).resolve().parent / "dataset.json"
SAMPLES = ROOT / "samples"
KS = (1, 3, 5)


def load_dataset(path: Path = DATASET) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_pipeline(embedder: str, llm=None, backend: str = "numpy") -> RAGPipeline:
    settings = replace(Settings(), embedder=embedder, vector_backend=backend)
    pipe = RAGPipeline(settings, build_embedder(settings), llm)
    for f in sorted(SAMPLES.iterdir()):
        pipe.add_file(f.name, f.read_bytes())
    return pipe


def is_evidence(chunk: Chunk, item: dict[str, Any]) -> bool:
    text = " ".join(chunk.text.lower().split())  # PDFs keep hard line wraps: normalise whitespace
    return chunk.doc_name == item["doc"] and all(" ".join(e.lower().split()) in text for e in item["evidence"])


def retrieval_metrics(pipe: RAGPipeline, dataset: Sequence[dict], cfg: RetrievalConfig) -> dict[str, float]:
    answerable = [d for d in dataset if d["answerable"]]
    unanswerable = [d for d in dataset if not d["answerable"]]
    hits = {k: 0 for k in KS}
    rr = 0.0
    passed = 0
    for item in answerable:
        found = pipe.retriever.retrieve(item["question"], cfg).items
        passed += bool(found)
        rank = next((i for i, r in enumerate(found, 1) if is_evidence(r.chunk, item)), None)
        if rank:
            rr += 1.0 / rank
            for k in KS:
                hits[k] += rank <= k
    gated = sum(not pipe.retriever.retrieve(d["question"], cfg).items for d in unanswerable)
    n = max(len(answerable), 1)
    return {
        **{f"hit@{k}": hits[k] / n for k in KS},
        "mrr": rr / n,
        "answerable_pass": passed / n,
        "unanswerable_gated": gated / max(len(unanswerable), 1),
    }


def generation_metrics(pipe: RAGPipeline, dataset: Sequence[dict], opts: AskOptions | None = None) -> dict[str, float]:
    """End-to-end quality of answers (needs an LLM; tests use a scripted one)."""
    opts = opts or AskOptions()
    chunk_by_id = {c.chunk_id: c for c in pipe.store.chunks}
    answerable = [d for d in dataset if d["answerable"]]
    unanswerable = [d for d in dataset if not d["answerable"]]
    keyword_ok = cited_evidence = with_citation = flagged = 0
    for item in answerable:
        ans = pipe.ask(item["question"], opts=opts)
        text = ans.text.lower()
        keyword_ok += all(k.lower() in text for k in item["answer_keywords"])
        cited_chunks = [chunk_by_id[c.chunk_id] for c in ans.citations
                        if c.number in ans.cited_numbers and c.chunk_id in chunk_by_id]
        # citation precision: at least one passage the answer cites really contains the evidence
        cited_evidence += any(is_evidence(c, item) for c in cited_chunks)
        with_citation += bool(ans.cited_numbers)
        flagged += bool(ans.warnings)
    refused = sum(pipe.ask(d["question"], opts=opts).status in ("no_context", "refused") for d in unanswerable)
    n = max(len(answerable), 1)
    return {
        "keyword_accuracy": keyword_ok / n,
        "citation_precision": cited_evidence / n,
        "answers_with_citation": with_citation / n,
        "warning_rate": flagged / n,
        "refusal_accuracy": refused / max(len(unanswerable), 1),
    }


def fmt_table(rows: dict[str, dict[str, float]]) -> str:
    cols = list(next(iter(rows.values())).keys())
    out = ["| Configuration | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, m in rows.items():
        out.append(f"| {name} | " + " | ".join(f"{m[c]:.2f}" for c in cols) + " |")
    return "\n".join(out)


def variants(base: RetrievalConfig) -> dict[str, RetrievalConfig]:
    return {
        "dense only": replace(base, mode="dense", use_mmr=False),
        "BM25 only": replace(base, mode="bm25", use_mmr=False),
        "hybrid (RRF)": replace(base, mode="hybrid", use_mmr=False),
        "hybrid + MMR (default)": replace(base, mode="hybrid", use_mmr=True),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedder", choices=("hashing", "minilm"), default="hashing")
    ap.add_argument("--min-dense", type=float, default=None)
    ap.add_argument("--sweep", action="store_true", help="sweep the dense relevance threshold")
    ap.add_argument("--with-llm", action="store_true", help="run end-to-end generation metrics")
    ap.add_argument("--json", type=Path, help="write all metrics to this file")
    ap.add_argument("--min-hit5", type=float, help="fail if the default configuration's hit@5 is below this")
    ap.add_argument("--min-gated", type=float, help="fail if fewer unanswerable questions are rejected")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:  # so that --with-llm sees the same .env file as the app
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    llm = build_llm(Settings.from_env(), None) if args.with_llm else None
    if args.with_llm and llm is None:
        print("--with-llm needs NVIDIA_API_KEY in the environment.", file=sys.stderr)
        return 2
    pipe = build_pipeline(args.embedder, llm)
    data = load_dataset()
    n_a = sum(d["answerable"] for d in data)
    print(f"Embedder: {args.embedder} | corpus: {len(pipe.documents())} docs, {len(pipe.store)} chunks | "
          f"{n_a} answerable + {len(data) - n_a} unanswerable questions\n")

    base = pipe.retrieval_config(AskOptions(min_dense=args.min_dense))
    results: dict[str, Any] = {"embedder": args.embedder, "retrieval": {}}
    rows = {name: retrieval_metrics(pipe, data, cfg) for name, cfg in variants(base).items()}
    results["retrieval"] = rows
    print("### Retrieval\n\n" + fmt_table(rows) + "\n")

    if args.sweep:
        sweep = {}
        for t in [round(0.05 * i, 2) for i in range(0, 11)]:
            sweep[f"min_dense={t:.2f}"] = retrieval_metrics(pipe, data, replace(base, min_dense=t))
        keep = {k: {c: v[c] for c in ("answerable_pass", "unanswerable_gated", "hit@5")} for k, v in sweep.items()}
        results["sweep"] = keep
        print("### Threshold sweep (hybrid + MMR)\n\n" + fmt_table(keep) + "\n")

    if args.with_llm:
        gen = generation_metrics(pipe, data, AskOptions(min_dense=args.min_dense))
        results["generation"] = gen
        print("### Generation (end-to-end)\n\n" + fmt_table({"RAG pipeline": gen}) + "\n")

    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    default = rows["hybrid + MMR (default)"]
    failed = [name for name, floor, value in (("hit@5", args.min_hit5, default["hit@5"]),
                                              ("unanswerable_gated", args.min_gated, default["unanswerable_gated"]))
              if floor is not None and value < floor]
    if failed:
        print("Below the required floor: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    os.chdir(ROOT)
    raise SystemExit(main())
