# NordicPulse AI

**Financial and ESG KPIs from Nordic annual reports — found by AI, checked by code, every
number traced back to its page.**

NordicPulse reads the annual reports of **Novo Nordisk, Ørsted and Vestas (2024 and 2025)**
— six PDFs, 1,181 pages, 1,060 tables — and turns them into comparable, verifiable KPIs:
revenue, EBIT, net profit, cash flow, assets, equity, employees, Scope 1/2/3 emissions,
energy, renewable share, women in management and injury rate.

- **Hybrid search** over the reports (dense embeddings + BM25, fused with RRF), with
  company / year / table filters.
- **LLM extraction** with Claude and structured outputs: value, unit, page and a verbatim
  quote for every KPI.
- **Deterministic verification and normalization**: the quote must occur in the source
  passage and the number in the quote; units and currencies (ECB reference rates) are
  converted in code, never by the LLM.
- **MCP server**: the same capabilities as tools any AI assistant can call.
- **Streamlit app**: search with highlighted PDF pages, KPI comparison, pipeline overview.
- **Evaluation with ablations**: chunking (Docling vs PyMuPDF), retrieval method (hybrid vs
  dense vs BM25) and RAG vs giving the whole PDF to the model.

## Architecture

```mermaid
flowchart LR
    PDF[Annual report PDFs] -->|Docling on DTU HPC GPU| P[Parsed documents<br/>headings + tables]
    P --> C[Chunks<br/>tables kept whole,<br/>section path + page]
    C --> I[Index<br/>bge-small + FAISS<br/>+ BM25 → RRF]
    I --> E[Extraction<br/>Claude, structured output]
    E --> V[Verification +<br/>normalization<br/>units, ECB FX, ratios]
    I --> M[MCP server<br/>tools for assistants]
    V --> M
    I --> A[Streamlit app]
    V --> A
    V --> EV[Evaluation<br/>vs hand-labelled ground truth]
```

| Stage | Module | Output |
|---|---|---|
| Download | `nordicpulse.ingestion.download` | `data/raw/{company}_{year}.pdf` |
| Parse | `nordicpulse.ingestion.parse` (GPU, see [docs/hpc.md](docs/hpc.md)) | `data/processed/docling/`, `data/processed/pymupdf/` |
| Chunk | `nordicpulse.ingestion.chunking` | `data/processed/chunks/{docling,pymupdf_baseline}/` |
| Index | `nordicpulse.retrieval.index` | `indexes/{source}/` |
| Search | `nordicpulse.retrieval.search` (CLI), `Retriever` | ranked passages |
| Extract | `nordicpulse.extraction.extractor` | `data/processed/extractions/{model}/` |
| Normalize | `nordicpulse.normalization` | canonical units, EUR, ratios |
| Serve | `nordicpulse.mcp_server.server`, `app/streamlit_app.py` | MCP tools, web app |
| Evaluate | `eval/run_eval.py`, `nordicpulse.evaluation` | `eval/results/` |

## Setup

Python 3.11+ (developed with 3.12/3.14). From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[app,dev]"
```

PDF parsing with Docling needs a GPU and the `[parsing]` extra; it runs on the DTU HPC
cluster (instructions in [docs/hpc.md](docs/hpc.md)). Everything after parsing runs on a
laptop CPU.

For LLM extraction, put an Anthropic API key in a `.env` file (never committed):

```
ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

```bash
python -m nordicpulse.ingestion.download                 # 1. PDFs
# 2. parsing: on the HPC, see docs/hpc.md
python -m nordicpulse.ingestion.chunking                 # 3. chunks (Docling + PyMuPDF baseline)
python -m nordicpulse.retrieval.index                    # 4. search indexes (~25 min on CPU;
                                                         #    rebuilds reuse unchanged vectors)
python -m nordicpulse.retrieval.search "Scope 1 emissions" --company orsted --year 2025

python -m nordicpulse.extraction.extractor --dry-run     # 5. preview prompt + cost, no API call
python -m nordicpulse.extraction.extractor               #    all reports x all KPIs

streamlit run app/streamlit_app.py                       # 6. the app
python -m nordicpulse.mcp_server.server                  #    MCP server (see docs/mcp.md)
```

The KPI list, units and search queries live in [config/kpis.yaml](config/kpis.yaml); the
reports in [config/companies.yaml](config/companies.yaml).

## Evaluation

```bash
python eval/run_eval.py template      # empty ground-truth rows for every report x KPI
# fill in value, unit and source_page by hand in eval/ground_truth/kpis_ground_truth.csv
python -m nordicpulse.evaluation.long_context    # baseline: whole PDF to the model
python eval/run_eval.py all           # retrieval + extraction metrics -> eval/results/
```

- **Retrieval**: a passage is relevant if it covers the labelled page *and* contains the
  labelled number, so no manual chunk labels are needed and Docling and PyMuPDF chunks are
  judged by the same rule. Metrics: Hit@1/3/5/10, MRR@10.
- **Extraction**: a value is correct if it is within 1 % of the labelled value after
  normalization. Metrics: accuracy, precision when answered, page accuracy, precision of
  the "verified" flag, and cost.
- **Long-context baseline**: the whole report is uploaded (Files API) and the model is asked
  for all KPIs at once — the answer to "why not just give the PDF to the model?".

## Design decisions

- **Docling over plain text extraction** — financial figures live in tables; Docling keeps
  their structure, and tables become their own chunks with the header repeated when split.
- **Context headers in every chunk** (`Company · Annual Report year · section path`) so a
  passage is understandable on its own, for both the embeddings and the LLM.
- **Hybrid retrieval** — dense search finds paraphrases, BM25 finds exact terms such as
  "Scope 1"; Reciprocal Rank Fusion combines rankings without comparing their scores.
- **Row chunks, section prior and reranking** — each table row is also indexed as a short
  statement; consolidated / key-figure sections are favoured over parent-company and
  joint-venture notes; a cross-encoder reorders the top 30 (see Results).
- **The LLM never does arithmetic** — unit conversion, FX (ECB average rate for flows,
  year-end rate for balance-sheet items) and ratios are deterministic code, exposed to
  assistants as MCP tools.
- **Verification instead of trust** — every answer must quote its source; code checks the
  quote and the number against the passage that was actually sent.
- **Cheap by default** — Claude Haiku 5.5 for extraction; results are cached per KPI, so a
  run can be resumed without paying twice.

## Problems found and fixed

- **Parent company vs group** — reports contain two income statements with the same
  headings; a test question returned the parent company's revenue (€3.1bn) instead of the
  group's (€18.8bn). Passages are now labelled *Consolidated* or *Parent company*.
- **Lost statement titles** — Docling put the date line ("1 January – 31 December") at the
  same level as the title ("Income statement"), erasing the title from the section path.
- **CUDA on old GPUs** — the default PyTorch build had no kernels for the cluster's V100s;
  fixed with a pinned CUDA 12.6 build and a GPU smoke test before every job.
- **Non-ASCII paths** — FAISS could not write to a Windows folder containing "ú"; the index
  is now written from Python, with a regression test.

## Results

### Retrieval (20 labelled KPI values, development set)

A passage counts as found if it is on a page that states the labelled figure and contains
the number. One query per KPI, filtered by company and year; laptop CPU timings.

| Configuration | Hit@1 | Hit@3 | Hit@10 | MRR@10 | s / query |
|---|---|---|---|---|---|
| PyMuPDF fixed windows · hybrid | 15 % | 30 % | 75 % | 0.31 | 0.1 |
| Docling chunks · hybrid (starting point) | 5 % | 30 % | 75 % | 0.25 | 0.1 |
| + one chunk per table row | 35 % | 65 % | 75 % | 0.49 | 0.1 |
| + section prior (consolidated ↑, parent company / JV ↓) | 40 % | 60 % | 75 % | 0.52 | 0.1 |
| + MiniLM cross-encoder reranker (**app / MCP**) | 50 % | 65 % | 80 % | 0.60 | 2.7 |
| + bge-reranker-base instead (best, needs a GPU) | 55 % | 80 % | 85 % | 0.66 | 20+ |

What the extraction LLM receives (several KPI-specific queries, up to 12 passages): the
labelled figure is in the context for **85 % → 100 %** of the KPIs after the improvements.

Takeaways: whole tables are hard to retrieve for a single figure — indexing each table row
as a short labelled statement ("Revenue — 2025: 73,244 | 2024: 71,034 (DKKm)") was the
largest gain. A cross-encoder fixes the ordering; the large bge reranker is best but too
slow on a laptop CPU, so the interactive tools use the small MiniLM model. Docling's
structure only pays off together with table-aware chunking (plain hybrid search on
Docling chunks was no better than on PyMuPDF windows).

Caveats: the 20 values (6 KPIs × 3 companies, 2024-2025) were used while tuning the
KPI search queries, so they are a development set; the hand-labelled ground truth is the
held-out test. Full tables: [eval/results/summary.md](eval/results/summary.md).

### Extraction

_To be added after the LLM extraction has run (`python -m nordicpulse.extraction.extractor`,
then `python eval/run_eval.py all`)._

## Project layout

```
app/                 Streamlit app (entry point + one file per page)
config/              companies.yaml (reports), kpis.yaml (KPI catalogue)
data/fx/             ECB exchange rates (committed)
docs/                hpc.md (parsing on the cluster), mcp.md, deploy.md
eval/                ground truth, run_eval.py, results/
scripts/             HPC job scripts, inspect_chunks.py
src/nordicpulse/     ingestion, retrieval, extraction, normalization, mcp_server,
                     evaluation, app helpers
tests/               pytest suite (no GPU, network or API key needed)
```
