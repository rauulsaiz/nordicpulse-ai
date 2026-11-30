# Deploying the demo app (Streamlit Community Cloud)

The app (`app/streamlit_app.py`) can be published for free on
[Streamlit Community Cloud](https://share.streamlit.io/), so anyone can open it from a
link. Official guide: <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app>.

## What the deployment contains

| Needed by the app | In git? | Size |
|---|---|---|
| Docling chunks `data/processed/chunks/docling/*.jsonl` + `stats.csv` | yes | ~7 MB |
| Search index `indexes/docling/` (FAISS + ids + hashes + meta) | yes | ~11 MB |
| Parsing summary `data/processed/processing_summary.csv` | yes | < 1 KB |
| Page texts `data/processed/pymupdf/` (chat tool `read_pages`) | yes | ~5 MB |
| Extracted KPIs `data/processed/extractions/` (once run) | yes | small |
| Evaluation results `eval/results/` (once run) | yes | small |
| Report PDFs `data/raw/*.pdf` | **no** (88 MB) | downloaded by the app from the official URLs in `config/companies.yaml` the first time a page is shown |
| Embedding model `BAAI/bge-small-en-v1.5` | no | downloaded from Hugging Face on first search |

`.gitignore` lists exactly these exceptions. Only the chat calls an LLM: it needs
`ANTHROPIC_API_KEY` in the app's **secrets** (never in the repository). Without it the other
pages still work. Anyone with the link spends from that key, so use a separate key with a
monthly spend limit.

## Dependencies

Community Cloud reads `requirements.txt` from the repository root (it takes precedence over
`pyproject.toml`). Ours installs the project with its `[app]` extra and a CPU-only PyTorch:

```
--extra-index-url https://download.pytorch.org/whl/cpu
torch
.[app]
```

Community Cloud installs `requirements.txt` with uv (falling back to pip); both accept these
lines, but the Streamlit docs do not mention them explicitly, so check the build log on the
first deploy. If the PyTorch line causes trouble, delete the first two lines: the default
PyTorch wheel also works, it is just much larger.

Resources (Streamlit docs, approximate and subject to change): up to ~2.7 GB RAM and 2 CPU
cores. The app uses well under that (bge-small + a 7,000-vector index). Apps without
traffic for 12 hours go to sleep and wake up on the next visit (about a minute).

## Steps

1. Merge the work into `main` and push it to GitHub (the repository is public).
2. Sign in at <https://share.streamlit.io/> with GitHub (you need admin rights on the repo).
3. Click **Create app** → **Yup, I have an app**.
4. Repository: `rauulsaiz/nordicpulse-ai`, branch: `main`,
   main file path: `app/streamlit_app.py`. Optionally choose a custom app URL.
5. **Advanced settings** → Python version **3.12**; under **Secrets** add
   `ANTHROPIC_API_KEY = "sk-ant-..."` → Save.
6. Click **Deploy** and follow the build log. The first start takes a few minutes
   (installing PyTorch, downloading the embedding model).
7. Open the app, try a search and "Show the PDF page" (the first page of each report takes a
   few seconds longer while its PDF is downloaded).

## Updating

Every push to `main` redeploys the app automatically. After re-chunking or re-indexing,
commit the new `data/processed/chunks/docling/` and `indexes/docling/` files together, or
the app refuses to load a stale index.
