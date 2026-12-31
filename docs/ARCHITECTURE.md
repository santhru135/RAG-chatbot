# Architecture

## Components

```mermaid
flowchart LR
  subgraph ui["Streamlit (app.py, ui/)"]
    SB["sidebar.py"]
    CH["chat.py"]
    ST["state.py"]
  end
  subgraph core["ragchat/"]
    PL["pipeline.py"]
    ING["ingestion/"]
    CK["chunking.py"]
    VS["vectorstore.py"]
    RT["retrieval.py"]
    MEM["memory.py"]
    PR["prompts.py"]
    LLM["llm.py"]
    CIT["citations.py"]
    EMB["embeddings.py"]
  end
  SB --> PL
  CH --> PL
  ST --> PL
  PL --> ING
  PL --> CK
  PL --> VS
  PL --> RT
  PL --> MEM
  PL --> PR
  PL --> LLM
  PL --> CIT
  VS --> EMB
  RT --> VS
  RT --> EMB
  ING --> FC[("Firecrawl v2 API")]
  LLM --> NIM[("NVIDIA NIM API")]
  VS --> DISK[("data/workspace/")]
```

`pipeline.py` is the only coordinator. Nothing under `ragchat/` imports Streamlit.

## Data types (`models.py`)

`ParsedDocument` (with `Page`s) → `Chunk`s → `RetrievedChunk`s → `Answer` with `Citation`s. Page number, section label
and URL are copied from `Page` to `Chunk` to `Citation`, which is how a citation points back to its source.

## Ingestion

```mermaid
sequenceDiagram
  participant U as Sidebar
  participant P as RAGPipeline
  participant F as Firecrawl
  participant S as ChunkStore
  alt File upload
    U->>P: add_file(name, bytes)
    P->>P: load_document: type, size and page checks
  else Website
    U->>P: add_url(url, limits)
    P->>P: validate_url
    P->>F: POST /v2/crawl
    loop until completed, failed or timed out
      P->>F: GET /v2/crawl/id
    end
    F-->>P: markdown and metadata per page
  end
  P->>P: chunk_document
  P->>S: add_document (embed first, then change the index)
  S->>S: save index, then manifest
```

- **Files:** PDF, DOCX, Markdown, TXT, CSV. Identical bytes are ignored. A different file with the same name is kept
  under a numbered name with a warning.
- **Websites:** one source per submitted URL, one `Page` per crawled page. Error pages, near-empty pages and identical
  pages are dropped. Resubmitting a URL replaces the source. Defaults: 10 pages, depth 2.
- **Chunking:** about 800 characters, 120 overlap, never across a page. Large Markdown tables repeat their header;
  long CSV rows repeat their first column.

## Answering a question

1. Keep the last 4 complete question/answer pairs that only cite sources still selected.
2. If the question looks like a follow-up, ask the model to rewrite it (only when a key is set).
3. A whole-document request ("summarize these documents") takes excerpts sampled evenly from each source.
4. Otherwise: exact dense search and BM25, 20 candidates each, merged by Reciprocal Rank Fusion (k = 60).
5. A passage passes if cosine similarity ≥ 0.25 or it covers ≥ 60 % of the query's weighted terms.
6. MMR (λ = 0.7) picks up to 5 passages; the context is capped at 12,000 characters.
7. In strict mode with no passage, reply "not found" without calling the model.
8. Stream the answer from `POST /v1/chat/completions` (model `nvidia/nemotron-3.5-lightning-30b-a3b`, reasoning off).
9. Remove invalid citation numbers and images, flag figures absent from the cited passages, set the status badge.

## Models and storage

| Item | Value |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, normalised |
| Vector index | FAISS `IndexFlatIP` (inner product = cosine); NumPy fallback |
| Persistence | `data/<token>/manifest.json` (documents and chunk text) and `index-<hash>.bin` |

The index is exact and ranks every chunk, then breaks ties by row order, so FAISS and NumPy give the same results. On
load, a damaged index or one made by another embedding model is rebuilt from the saved text.

## Failure handling

| Failure | Behaviour |
|---|---|
| NVIDIA 429, 5xx, timeout | Up to two retries, only before any text has been shown |
| NVIDIA 401/403, 404/410 | Immediate message about the key or an unavailable model |
| Firecrawl error | Message in the sidebar; a timed-out POST is not repeated, to avoid paying twice |
| Embedding model unavailable | "The embedding model failed" message |
| Invalid setting | "Configuration error" on the page |

## Trust boundaries

The `?kb=` token is a capability link, not authentication. Document and web text is untrusted: it is delimited in the
prompt and cannot close the context block, and images are stripped from answers. These reduce prompt-injection risk;
they do not remove it. With AI answers on, questions, recent turns and retrieved passages go to NVIDIA.
