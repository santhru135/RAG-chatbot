# Testing

## Commands

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q -rs
python -m evaluation.run_eval --min-hit5 0.80 --min-gated 0.35

# real browser (optional)
pip install playwright==1.63.0 && playwright install chromium
python -m tests.browser_check --shots shots        # add --embedder minilm to use the real model

# live services (uses your quota and credits)
RAGCHAT_TEST_MINILM=1 python -m pytest -q tests/test_integration_faiss_embeddings.py
python scripts/verify_e2e.py --url https://a-site-you-may-crawl.example
```

On Windows PowerShell set the variable first: `$env:RAGCHAT_TEST_MINILM="1"`.

## What is real and what is a stand-in

| Layer | Real | Stand-in | Not proven |
|---|---|---|---|
| Unit tests | Parsing, chunking, retrieval logic, prompts, config | Hashing embedder, scripted LLM | Model behaviour |
| FAISS tests | `faiss-cpu` indexing, save, reload, rebuild | Hashing embedder | |
| `sentence-transformers` tests | Library loading, encoding, normalising | Tiny random model | MiniLM, retrieval quality |
| Firecrawl / NVIDIA tests | HTTP requests, streaming parser, errors | Local server (`tests/standin.py`) | That the live APIs match |
| `AppTest` | Streamlit script and widgets | Both APIs, embedder | Uploader, layout |
| Browser checks | Server, Chromium, upload, download, reload | Both APIs, embedder by default | Live answers |
| Evaluation | Retrieval pipeline | Hashing embedder unless `--embedder minilm` | Answer quality without `--with-llm` |

## Last results (27 December 2026, Linux)

| Check | Result |
|---|---|
| `requirements-dev.txt`, Python 3.12 | Installed with `uv`; `uv pip check` reports no conflicts |
| `requirements-dev.txt`, Python 3.10 and 3.11 | Resolves; not installed |
| pytest, full requirements, 3.12 | 177 passed, 0 failed, 1 skipped (real MiniLM) |
| pytest, CI requirements, 3.10 | 174 passed, 0 failed, 4 skipped (no torch) |
| Browser checks, Chromium | 15 of 15 passed |
| ruff | Passed |
| Evaluation (hashing) | hit@5 0.85, unanswerable rejected by retrieval 0.38 |
| MiniLM, live Firecrawl, live NVIDIA | **Not run** (hosts unreachable, no keys) |
| Docker build, Windows, macOS, hosted CI | **Not run** |
