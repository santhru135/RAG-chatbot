# Testing

## Commands

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q -rs
python -m evaluation.run_eval --min-hit5 0.80 --min-gated 0.35

# real browser (optional)
pip install -r requirements-browser.txt
playwright install chromium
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

## Last results (30 December 2026, Linux)

| Check | Result |
|---|---|
| Fresh venv, Python 3.12, `pip install -r requirements-dev.txt` | Installed; `pip check` clean |
| pytest, full requirements, 3.12 | 188 passed, 0 failed, 1 skipped (real MiniLM) |
| pytest, CI requirements, 3.10 and 3.11 | 185 passed, 0 failed, 4 skipped each (no torch) |
| Browser checks, Chromium, Streamlit 1.54 | 15 of 15 passed |
| Windows dependency resolution, 3.10 - 3.12 | Resolves (not installed on Windows) |
| MiniLM, live Firecrawl, live NVIDIA, `verify_e2e.py` to completion | **Not run** (hosts unreachable, no keys) |
| Docker build, Windows run, hosted CI | **Not run** |

## Known dependency advisories

`pip-audit` still reports advisories for `torch`, `transformers`, `sentence-transformers` and `pillow` (a Streamlit
dependency). The fixes need major upgrades of the embedding stack, or a Pillow release Streamlit 1.54 does not allow.
The app loads one fixed, trusted model and never passes uploaded images to Pillow, which limits exposure; this is a
judgement, not a proof. Do not point `RAGCHAT_EMBEDDING_MODEL` at an untrusted model. Re-run
`pip-audit` before any public deployment.
