# Deployment guide

> **Status of this guide:** the app starts and passes browser checks when run directly with Python. The Dockerfile,
> Compose file and every hosting platform below are **untested** (no Docker daemon or hosting account was available),
> and platform limits change, so check the provider's current documentation.

## 0. Before you deploy: protect your key and budget

A public demo that uses **your** `NVIDIA_API_KEY` lets anyone spend your credits. Choose one:

| Strategy | How |
|---|---|
| **Bring your own key (recommended)** | Do **not** set `NVIDIA_API_KEY` on the server. Without it the app runs in *retrieval-only mode*, and visitors paste their own key in the sidebar (held in server memory for their session). |
| **Server key + limits** | Set `NVIDIA_API_KEY` as a *secret*, and keep `RAGCHAT_MAX_QUESTIONS_PER_SESSION` low (e.g. `20`) and `RAGCHAT_MAX_UPLOAD_MB` modest. |

For a public demo also set `RAGCHAT_PERSIST=false`, and leave `FIRECRAWL_API_KEY` unset so visitors use their own
credits. Persisted workspaces need a persistent disk; on ephemeral hosts they vanish on redeploy. With plain
`docker run`, add `-v rag-data:/app/data`.

Never put a key in the repository, a Dockerfile `ENV`, or a screenshot.

## 1. Hugging Face Spaces (Docker)

Why: Docker support and a public URL for your portfolio. Spaces embeds the app in an iframe, so visitors may not see
the `?kb=` link; set the variable `RAGCHAT_PERSIST=false`.

1. Create an account at <https://huggingface.co> and a **New Space**: *SDK = Docker*, hardware = *CPU basic (free)*.
2. In the Space → **Settings → Variables and secrets**
   * (optional) secrets `NVIDIA_API_KEY` and `FIRECRAWL_API_KEY`
   * variable `STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION` = `false` (needed because Spaces embeds apps in an iframe;
     without it file uploads can fail with a 403).
3. Spaces reads its configuration from a YAML block at the top of `README.md`. Do this on a **separate branch** so
   your GitHub README stays clean:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git checkout -b space
   ```
   Add this block to the very top of `README.md`:
   ```yaml
   ---
   title: AI Document Assistant
   emoji: 🧿
   colorFrom: blue
   colorTo: gray
   sdk: docker
   app_port: 8501
   pinned: false
   ---
   ```
   ```bash
   git commit -am "Add Spaces config"
   git push space space:main        # use a Hugging Face access token (write) as the password
   git checkout main
   ```
4. Watch **Logs**; the first build takes several minutes (torch + model download). The URL is
   `https://huggingface.co/spaces/<your-username>/<space-name>`.

## 2. Render (Docker)

1. Push the repo to GitHub. In Render: **New → Blueprint** and select the repo (it reads `render.yaml`).
2. Enter `NVIDIA_API_KEY` (and optionally `FIRECRAWL_API_KEY`) in the dashboard if you want a server key (or leave it empty for bring-your-own-key).
3. Note: `render.yaml` uses the **starter** plan. The 512 MB free tier is expected to be too small for torch + MiniLM
   (estimate, not measured). Cold starts on free tiers are slow; the model is baked into the image to help.

## 3. Any Docker host (VPS, Cloud Run, Azure Container Apps, Fly.io, …)

```bash
docker build -t rag-chatbot .
docker run -d --name rag -p 8501:8501 --env-file .env -v rag-data:/app/data --restart unless-stopped rag-chatbot
```
The container honours `$PORT` (Cloud Run / Heroku style) and exposes a health endpoint at `/_stcore/health`.
Put it behind HTTPS (a reverse proxy such as Caddy/Nginx, or the platform's built-in TLS).

## 4. Streamlit Community Cloud (no Docker)

Connect the GitHub repo, main file `app.py`, add `NVIDIA_API_KEY` under *Secrets* (`NVIDIA_API_KEY = "..."`).
Choose Python 3.12 or older in the advanced settings. The app reads environment variables; if a root-level secret is
not picked up, paste the key in the sidebar. Caveat: the platform's memory limit is small; torch + MiniLM may not fit. If it crashes, set
`RAGCHAT_EMBEDDER=hashing` for a (lexical, lower-quality) demo, or use option 1.

## Verification checklist (do this after the first deploy)

- [ ] The page loads and the sidebar shows *Awaiting documents*.
- [ ] **Load sample documents** → 4 documents appear with page/chunk counts.
- [ ] Ask *"How many days of paid annual leave do employees get?"* → answer cites **handbook, page 2**.
- [ ] Ask a follow-up *"And what about sick leave?"* → an *Interpreted as…* line appears.
- [ ] Ask *"What is the capital of France?"* → refused ("couldn't find this in your documents").
- [ ] A file over 20 MB or of another type is refused by the uploader; a damaged PDF shows an error message.
- [ ] Remove a document → it disappears from answers.
- [ ] Logs contain no API key.
- [ ] Run `python scripts/verify_e2e.py --url <site you may crawl>` locally with the same keys.
- [ ] Enter `http://localhost` as a website: it is rejected.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Model is not available on NVIDIA NIM" | The model was retired. Set `RAGCHAT_LLM_MODEL` to a current one from build.nvidia.com. |
| `pip install` finds no matching `torch`, or `ModuleNotFoundError` for `dotenv` / `requests` | Use Python 3.10, 3.11 or 3.12 in a new virtual environment, then `python -m pip install -r requirements.txt` and check that it finishes without an error. |
| "Firecrawl API key was rejected" / "out of credits" | Check the key and balance at firecrawl.dev. |
| Import of `sentence_transformers` / `scipy` seems to hang | Run `python scripts/diagnose_env.py` and follow what it reports. |
| "The embedding model failed" | The first run downloads it; check network access to huggingface.co. |
| "The NVIDIA API key was rejected" | Key invalid/expired, or no access to the chosen model: check `RAGCHAT_LLM_MODEL`. |
| Upload fails with 403 on Spaces | Set `STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false` (step 1.2). |
| `?kb=` link opens an empty workspace | Persistence is off, or the host wiped its disk. Mount a volume at `/app/data`. |
| Out-of-memory / container killed | Use a larger instance, or `RAGCHAT_EMBEDDER=hashing` (lower quality). |
| Slow first answer | The embedding model loads on first use; it is baked into the Docker image so this is a few seconds, not a download. |
