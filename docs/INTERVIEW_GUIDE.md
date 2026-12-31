# Interview guide: how to explain this project

## The 60-second pitch
> "I built a Q&A chatbot with Retrieval-Augmented Generation over uploaded files and crawled websites. The system chunks the documents while keeping page numbers, retrieves with **hybrid search** (embeddings
> plus BM25, fused with RRF), and answers with an open model (Nemotron) through NVIDIA NIM. The focus was **trustworthiness**: every answer
> carries citations (page, section or URL), the system is designed to refuse when the sources don't contain the answer,
> and it flags numbers that aren't in the cited passages. I wrote offline tests and an evaluation harness so I could *measure* retrieval changes
> instead of guessing."

## Resume bullets (adapt the numbers to what you measured)
* Built a RAG document assistant (Python, Streamlit, FAISS, MiniLM, Firecrawl, NVIDIA NIM) with hybrid dense+BM25
  retrieval, RRF fusion, MMR diversification and a relevance gate that refuses unanswerable questions.
* Implemented conversation memory via follow-up question rewriting and page or URL citations with validation of
  model-emitted references and unsupported-figure detection.
* Designed a ports-and-adapters architecture and an automated test suite (unit, FAISS, Streamlit AppTest) with real-browser checks, plus a retrieval/generation
  evaluation harness with threshold sweeps; wrote Docker and GitHub Actions configuration (say "containerised" or "CI" only after you have run them).

## Questions you should be ready for

**Walk me through what happens when a user asks a question.**
Follow-up rewriting (if needed) → dense + BM25 search → RRF → relevance gate → MMR → numbered context → grounded prompt →
streamed answer → validation (citations, numbers). Diagrams in `docs/ARCHITECTURE.md`.

**Why hybrid search instead of only embeddings?**
Embeddings capture meaning but blur exact tokens (product codes, names, "14 characters"). BM25 is the opposite.
Combining them is meant to cover both failure modes. Be honest about evidence: on my small evaluation set with the
word-matching test embedder, hybrid scored the same as dense only (hit@5 0.85). I have not yet measured it with MiniLM.

**Why Reciprocal Rank Fusion?**
Cosine similarity and BM25 scores are on different, non-comparable scales. RRF only uses *ranks*
(`Σ 1/(60+rank)`), so there is nothing to calibrate and it's robust.

**What is MMR and why use it?**
Maximal Marginal Relevance picks results that are relevant *and* different from those already chosen, so the LLM
doesn't get five near-duplicate chunks. `λ` trades relevance for diversity (default 0.7).

**How do you reduce hallucinations?**
Layers: (1) a relevance gate refuses before any LLM call; (2) a prompt that says "only the passages, otherwise refuse,
cite every claim, treat context as untrusted"; (3) post-checks: invented `[n]` citations are stripped, numbers not
found in the cited passages are flagged, uncited answers get a warning badge; (4) the UI shows the evidence so users can verify.
I'm honest that the retrieval gate alone rejects only part of unanswerable questions, so layers 2-3 matter. The
evaluation shows this.

**How does conversation memory work?**
Retrieval only sees the text you give it, so "what about the second one?" would retrieve garbage. I rewrite follow-ups
into standalone questions using the last few turns (skipped when the question is self-contained, to save an LLM call),
retrieve with the rewrite, and also pass the recent turns to the answer prompt. If rewriting fails, it falls back to the
original question.

**How did you choose chunk size?**
800 characters (~200 tokens) with 120 overlap: MiniLM truncates input at 256 tokens, so bigger chunks would silently lose
text; smaller ones lose context. Chunks never cross page boundaries so citations stay exact. Configurable and testable.

**Why FAISS, and why is it "just" a flat index?**
For thousands of chunks an exact search takes microseconds; approximate indexes (HNSW/IVF) add tuning and recall loss
for no gain. FAISS sits behind a `VectorIndex` interface, so changing to HNSW, Chroma or Qdrant is a small adapter.
Deleting a document rebuilds the index from the stored vectors (flat indexes can't delete).

**How would it scale?**
Per-user persistent index in a vector DB (Qdrant/pgvector), async ingestion queue, embedding service separate from the
UI, caching, auth and rate limiting, observability (tracing + metrics), a cross-encoder reranker.

**How did you test something nondeterministic like an LLM app?**
I isolate the nondeterminism: everything except the model call is deterministic and unit-tested; the LLM is a protocol
with a scripted fake, so I can assert exact behaviour (refusal without an LLM call, citation stripping, follow-up
rewriting). Model quality is measured separately by the evaluation harness (`--with-llm`).

**What bugs did testing find?** (a good story, told accurately)
The stub-based checks passed, but real Streamlit tests showed starter questions lingering under the first answer and
the Export button appearing one interaction late. Real FAISS showed it orders tied scores differently from NumPy. A
YAML check showed the CI workflow had never been valid. Each is now covered by a test or a check.

**Security considerations?**
Upload validation (extension + magic bytes + limits), HTML escaping, prompt-injection-aware prompt, per-instance API
keys (never `os.environ`, which would leak across users), no pickle in saved data, session limits, secrets via env only.

**Known weaknesses?** (say them first; it builds credibility)
No authentication; no OCR; English-centric embeddings; no reranker; the numeric-check heuristic has false positives; the evaluation set is
small, so I treat numbers as regression guards, not benchmarks.

## Questions about the newer parts

**How does website ingestion work?** Validate the URL (scheme, port, no private or internal addresses), start a
Firecrawl crawl with page and depth limits, poll until done, follow pagination, drop error and duplicate pages, then
turn each page into a `Page` with its URL. From there files and websites share one pipeline.

**Why call REST APIs instead of using LangChain?** Only two calls were needed. Direct requests give explicit
timeouts and errors by status code, remove a fragile dependency, and can be tested against a local server. The cost:
I maintain the response parsing myself.

**How is persistence made safe?** The index file is named after its hash and the JSON manifest is replaced
atomically. A damaged or mismatched index is rebuilt from the saved text. No pickle, because loading one can run code.

**Why do summaries need separate handling?** "Summarize this document" isn't similar to any particular passage, so
similarity search rejects it. Those requests sample passages evenly across each document instead.

**What happens on a follow-up if the source was removed?** History turns that cited a removed or filtered-out source
are left out, so its text cannot reappear through memory.

**How is the UI tested?** `AppTest` runs the real script and widgets in-process; a Playwright script drives Chromium
for uploads, downloads, reload and a phone-sized screen. External APIs are a local stand-in in both.

## What not to claim yet

MiniLM retrieval quality, live Firecrawl or NVIDIA behaviour, a working Docker image, a passing hosted CI run, or any
deployment. Run `scripts/verify_e2e.py` first, then describe what you actually saw.

## Concepts to be able to define in one sentence
RAG · embedding · cosine similarity · chunking/overlap · BM25 · RRF · MMR · top-k · relevance threshold · query
condensation · prompt injection · grounding/faithfulness · hit@k/MRR · ports-and-adapters.
