# 🧿 AI Document Assistant: RAG over your files and websites

[![CI](https://github.com/santhru135/RAG-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/santhru135/RAG-chatbot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Upload PDF, Word, Markdown, text or CSV files, or give it a website URL, then chat with the content. Answers carry
citations (page, section or URL) with the supporting snippet, and the assistant is instructed to say when the
sources don't contain the answer.

> **Verification status:** automated and real-browser tests pass with real Streamlit and FAISS. MiniLM, Firecrawl and
> NVIDIA NIM have **not** been run live yet (see [docs/TESTING.md](docs/TESTING.md)). Run
> `python scripts/verify_e2e.py` with your keys before relying on them.

## Problem statement

A general chat model doesn't know your handbook or your website, and will often guess. Retrieval-Augmented
Generation finds the relevant passages first and asks the model to answer only from them, with references a reader
can check.

## ✨ Features

| Area | What it does |
|---|---|
| **Files** | PDF (page numbers kept, repeated headers/footers removed), DOCX (headings and tables), Markdown, TXT, CSV (column names kept, also for long rows). Size, type and page limits. |
| **Websites** | Bounded Firecrawl crawl (pages and depth), page URL and title kept for citations, private and local addresses rejected, resubmitting a URL refreshes it. |
| **Retrieval** | Dense (MiniLM + FAISS) + BM25, Reciprocal Rank Fusion, relevance gate, MMR, per-source filter, sampled excerpts for whole-document summaries. |
| **Chat** | Streaming answers, follow-up rewriting, history limited to complete turns from sources still selected. |
| **Citations** | `[n]` markers checked against the passages actually sent; clickable web links; unsupported figures flagged. |
| **Persistence** | Each workspace is saved to disk and reopened from its `?kb=` link after a restart. |
| **Safety** | Escaped HTML, images stripped from answers, document text can't close the context block, no pickle, timeouts and retries. |

## 🏗️ Architecture

```mermaid
flowchart TD
  F["Uploaded file"] --> P["Validate and parse"]
  W["Website URL"] --> S["URL safety check"] --> FC["Firecrawl REST crawl"]
  P --> C["Chunk"]
  FC --> C
  C --> E["Embed with MiniLM"] --> K[("FAISS index and chunk text")]
  Q["Question"] --> RW["Rewrite follow-up if needed"]
  RW --> O{"Whole-document request?"}
  O -- yes --> SA["Sample excerpts"]
  O -- no --> H["Dense + BM25, RRF, relevance gate, MMR"]
  K --> SA
  K --> H
  H -- nothing relevant, strict mode --> N["Not found, no LLM call"]
  H -- passages --> G["NVIDIA NIM REST API"]
  SA --> G
  G --> V["Check citations and figures"] --> A["Answer with sources"]
```

Without an NVIDIA key the app shows the retrieved passages instead of calling a model. The core package
(`ragchat/`) never imports Streamlit. Full detail, including module responsibilities and data formats, is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 🧰 Tech stack

| Layer | Choice | Why |
|---|---|---|
| UI | Streamlit | Quick to build and deploy a chat interface in Python. |
| LLM | Nemotron 3.5 Lightning on NVIDIA NIM, called over its OpenAI-compatible REST API | Explicit timeouts and status-code errors, no SDK to pin. |
| Web | Firecrawl v2 REST API | Handles rendering and HTML-to-Markdown. |
| Embeddings | all-MiniLM-L6-v2 (`sentence-transformers`) | Small and fast on CPU; English-focused. |
| Vector search | FAISS `IndexFlatIP` (NumPy fallback) | Exact search is fast enough at this scale. |
| Parsing | pypdf, python-docx, Python `csv` | Lightweight. |
| Quality | unittest/pytest, ruff, GitHub Actions | Repeatable offline tests. |

## 🚀 Quick start (local)

**Prerequisites:** Python 3.10, 3.11 or 3.12. For written answers, an NVIDIA API key (<https://build.nvidia.com>); for
website ingestion, a Firecrawl key (<https://firecrawl.dev>).

> **Check your Python version first.** The pinned `torch` has no build for Python 3.13 or newer. pip then rejects the
> whole file and installs **nothing**, which shows up later as `ModuleNotFoundError: No module named 'dotenv'`.

`requirements.txt` runs the app and `scripts/verify_e2e.py`. `requirements-dev.txt` includes it and adds the test
tools, so use the dev file (one command, not both) if you want to run tests.

<details open><summary><b>Windows (PowerShell)</b></summary>

```powershell
git clone https://github.com/santhru135/RAG-chatbot.git
cd RAG-chatbot
py -0                                   # lists installed Pythons; you need 3.10, 3.11 or 3.12
py -3.12 -m venv .venv                  # if .venv already exists with another version, delete it first
.venv\Scripts\Activate.ps1
python --version                        # must show 3.10 - 3.12
python -m pip install -r requirements-dev.txt
copy .env.example .env                  # then edit .env and add your API keys
streamlit run app.py
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` and activate again.
</details>

<details><summary><b>macOS / Linux</b></summary>

```bash
git clone https://github.com/santhru135/RAG-chatbot.git
cd RAG-chatbot
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env                    # then edit .env and add your API keys
streamlit run app.py
```
</details>

On Linux, pip's default torch build includes CUDA libraries and needs several GB. For a CPU-only install, run
`pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu` before the requirements.

Open <http://localhost:8501>, click **✨ Load sample documents** and ask *"How many days of paid annual leave do
employees get?"*. The first run downloads the embedding model (≈90 MB).

No API key? The app still runs in **retrieval-only mode** (shows the most relevant cited passages), and visitors can
paste their own key in the sidebar.

## 🩺 If loading the model hangs or fails

```powershell
python scripts/diagnose_env.py
```

It shows which Python is running, whether packages match `requirements.txt`, and imports each library separately with
a time limit, printing the stack of whatever stalls. If packages are missing, outside the virtual environment or at
other versions, delete `.venv` and repeat the setup above. A first import on Windows can be slow while antivirus scans
new files, so let it finish once before interrupting.

## ▶️ Example usage

1. Click **Load sample documents** and ask *"How many days of paid annual leave do employees get?"*, then
   *"And what about sick leave?"*.
2. Paste a site you're allowed to crawl under **Add a website**, choose limits, and press **Crawl and index**.
3. Use **Search only in** to restrict questions to one source; ask *"Summarize these documents"* for an overview.
4. Bookmark the page address to come back to this knowledge base.

## ✅ Verify with the real services

```bash
python scripts/verify_e2e.py --url https://a-site-you-may-crawl.example
```
Checks ingestion, FAISS, cited answers, follow-ups, refusals, summaries, restart persistence and website answers,
and writes `verification_report.md`. It uses your API quota and crawl credits.

### Docker
```bash
docker build -t rag-chatbot .
docker run --rm -p 8501:8501 -e NVIDIA_API_KEY=your_key rag-chatbot
# or: docker compose up --build   (reads .env; needs Compose 2.24+)
```
The Docker image has not been built or run yet.

## ⚙️ Configuration

All settings are environment variables (see [`.env.example`](.env.example)); defaults are sensible.

| Variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY` | – | Server-side default key (optional). |
| `FIRECRAWL_API_KEY` | – | Needed for websites (or paste it in the sidebar). |
| `RAGCHAT_LLM_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | A chat model on NVIDIA NIM. Models get retired; check the catalog. |
| `RAGCHAT_CRAWL_MAX_PAGES` / `_DEPTH` | `10` / `2` | Upper limits per website. |
| `RAGCHAT_PERSIST`, `RAGCHAT_DATA_DIR` | `true`, `data` | Saved knowledge bases. Use `false` for a public demo. |
| `RAGCHAT_EMBEDDER` | `minilm` | `hashing` = offline lexical embedder (tests / demos). |
| `RAGCHAT_CHUNK_SIZE` / `_OVERLAP` | `800` / `120` | Characters per chunk / overlap. |
| `RAGCHAT_TOP_K` | `5` | Passages sent to the LLM. |
| `RAGCHAT_MIN_DENSE_SCORE` | model default (`0.25` for MiniLM) | Relevance threshold; tune it with the sweep below. |
| `RAGCHAT_MAX_UPLOAD_MB`, `_MAX_FILES`, `_MAX_QUESTIONS_PER_SESSION` | `20`, `10`, `100` | Abuse / cost limits. Above 20 MB also raise `maxUploadSize` in `.streamlit/config.toml`. |

[`.env.example`](.env.example) lists every setting.

## 🧪 Testing and evaluation

```bash
pip install -r requirements-dev.txt
python -m pytest -q                                  # unit, FAISS and Streamlit AppTest
python -m evaluation.run_eval --sweep                # retrieval metrics + threshold sweep
python -m evaluation.run_eval --embedder minilm      # same, with the production embedder
python -m evaluation.run_eval --with-llm             # answer quality (needs NVIDIA_API_KEY)
```

Real-browser checks and what each layer does and doesn't prove: [docs/TESTING.md](docs/TESTING.md).

**Evaluation set:** 4 sample documents (PDF, DOCX, CSV, Markdown), 33 answerable questions (some deliberately
paraphrased) and 8 unanswerable ones. Retrieval counts a hit when a retrieved chunk contains the evidence text.

Offline baseline (`--embedder hashing`, a **lexical** embedder, so this measures pipeline mechanics, not MiniLM):

| Configuration | hit@1 | hit@5 | MRR | answerable passes gate | unanswerable gated |
|---|---|---|---|---|---|
| dense only | 0.85 | 0.85 | 0.85 | 0.85 | 0.38 |
| BM25 only | 0.58 | 0.58 | 0.58 | 0.58 | 0.88 |
| hybrid (RRF) | 0.85 | 0.85 | 0.85 | 0.85 | 0.38 |
| **hybrid + MMR (default)** | 0.85 | 0.85 | 0.85 | 0.85 | 0.38 |

How to read it honestly:
* The corpus is small (19 chunks), so hit@1 = hit@5 and no benefit from hybrid search or MMR is visible. Re-run the
  harness on your own documents before claiming one.
* The misses are vocabulary mismatches ("*allowance*" vs "*reimbursed*", "*staff*" vs "*employees*") that a semantic
  embedding is meant to bridge. Run `--embedder minilm` to measure that on your machine.
* Retrieval alone rejects only 38 % of unanswerable questions with this lexical embedder: questions that share words
  with the corpus ("Who is the CEO of *Northwind Labs*?") still pass the gate. That is why there is a **second
  line of defence**: the grounded prompt instructs the model to refuse, and answers are checked afterwards
  (citation validation, unsupported-number detection). `--with-llm` measures the end-to-end refusal rate.
* Use `--sweep` to pick the relevance threshold for *your* embedder and documents.

## ☁️ Deployment

Step-by-step guides for **Hugging Face Spaces (recommended, free)**, Render, Docker and Streamlit Community Cloud
are in **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**. Public-demo tips (bring-your-own-key, limits) are included.

## 📁 Project structure

```
app.py                  Streamlit entry point
ragchat/                Core library, no Streamlit imports
  models.py, errors.py  Data classes and user-facing exceptions
  config.py             Validated settings from environment variables
  ingestion/            File loaders (loaders.py) and website ingestion (web.py)
  chunking.py           Boundary- and table-aware splitter
  embeddings.py         MiniLM and an offline hashing embedder
  vectorstore.py        FAISS/NumPy index, chunk store, persistence
  retrieval.py          BM25, RRF, MMR, relevance gate, summaries
  memory.py             History window and follow-up rewriting
  prompts.py            Grounded prompts and context formatting
  citations.py          Marker checks, snippets, figure check
  llm.py                NVIDIA NIM client
  pipeline.py           RAGPipeline: ties it together
ui/                     Sidebar, chat, HTML builders, CSS
scripts/                verify_e2e.py, make_samples.py
evaluation/             Dataset and metrics
samples/  tests/  docs/  (ARCHITECTURE, TESTING, DEPLOYMENT, INTERVIEW_GUIDE)
```

## ⚠️ Known limitations

* **No authentication.** The `?kb=` link is the only key to a saved workspace; anyone who has it can read and change it.
* **Data leaves your machine** when answering (NVIDIA) and crawling (Firecrawl).
* Two tabs on the same link can overwrite each other's saves; nothing expires old workspaces.
* Summaries use excerpts sampled across a document, not every passage. Counting and aggregation over CSVs is unreliable.
* English-focused embeddings; no OCR; PDF tables are extracted as plain text; no reranker.
* The figure check only tests presence in the cited passages; it does not prove a claim is supported.
* The relevance threshold (0.25) has not been tuned on MiniLM results.
* The URL check cannot prevent DNS rebinding; the fetch itself runs on Firecrawl's servers.

## 🗺️ Future improvements
Measured MiniLM threshold and reranking · authentication and a shared database · OCR · multilingual embeddings ·
LLM-judged faithfulness evaluation.

## 📜 History
This project began as a basic chunk-and-retrieve prototype; the original is preserved in git history under the tag
[`v0-original`](../../tree/v0-original).

## License
MIT: see [LICENSE](LICENSE). Built by **Santhru Mohan**.

