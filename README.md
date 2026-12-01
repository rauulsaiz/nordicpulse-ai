# NordicPulse AI

**Ask questions about Nordic annual reports and get answers you can check: every figure
links to the page it came from.**

**[Open the live demo](https://nordicpulse-ai-mmsaudqhcrtzmxicwwg5to.streamlit.app/)** (it may take about a minute to wake up)

## Summary

Annual reports hold the numbers investors and sustainability teams need, but they are long,
and every company uses its own layout, units and currency. Asking a language model directly
is risky: it can pick the wrong year, quote the parent company instead of the group, or get
the arithmetic wrong.

NordicPulse reads six annual reports (**Novo Nordisk, Ørsted and Vestas, 2024 and 2025**;
1,181 pages, 1,060 tables) and turns them into comparable financial and ESG figures. The
language model finds and reads; **ordinary code checks the quotes, converts units and
currencies, and does the maths**.

The Streamlit app lets you:

- **Ask the reports**: chat in English. An agent searches the reports, converts and compares
  values with tools, and shows the highlighted PDF page behind each cited figure.
- **Compare KPIs**: 14 KPIs (revenue, profit, emissions, energy, diversity, safety, ...) side
  by side in one currency.
- **Explore passages**: inspect what the search engine returns.
- **How it works**: the pipeline and its measured results.

### Results at a glance

| Question | Result |
|---|---|
| Are the extracted KPIs right? | **79 of 84 (94 %)** within 1 % of the label; 97.5 % when it gives an answer |
| Is the cited page right? | 94 % of the answers |
| What does a full extraction cost? | About **$0.04** (84 KPIs, Claude Haiku 5.5) |
| Why not give the model the whole PDF? | Same accuracy on the same 28 KPIs (25/28), at about **40 times the cost** ($0.62 vs $0.015) |
| Is the code tested? | Automated pytest suite that needs no GPU, network or API key |

These are development-set results with labels prepared with LLM assistance; see
[how to read them](#how-to-read-these-numbers).

### Skills and technologies

| Area | Used here |
|---|---|
| Document AI | Docling and PyTorch on a GPU cluster (DTU HPC, LSF), PyMuPDF |
| Search | sentence-transformers (bge-small), FAISS, BM25, Reciprocal Rank Fusion, cross-encoder reranking |
| LLM engineering | Claude API, structured outputs, tool-using agent, streaming, citations, MCP server |
| Data quality | Pydantic, quote checks, unit parsing, ECB exchange rates |
| Evaluation | Labelled KPI set, search ablations, whole-PDF baseline, cost tracking |
| App | Streamlit, Plotly |

## How it works

```mermaid
flowchart LR
    PDF[Annual report PDFs] -->|Docling on a GPU| C[Passages, tables<br/>and table rows]
    C --> I[Search index<br/>FAISS + BM25]
    I --> E[KPI extraction<br/>Claude, structured output]
    E --> V[Checks and<br/>normalization in code]
    V --> K[KPI comparison]
    V --> EV[Evaluation]
    I --> T[MCP tools<br/>search, read, convert, compare]
    T --> A[Chat agent]
    T --> X[Other AI assistants]
```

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

For LLM extraction and the chat, put an Anthropic API key in a `.env` file (never committed):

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
# fill in value, unit and source_page in eval/ground_truth/kpis_ground_truth.csv
python -m nordicpulse.evaluation.long_context --ids orsted_2025 vestas_2025   # paid; try --dry-run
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
- **Units written freely** — correct values were lost because of units such as
  "Mt CO2e (million t CO2e)". The parser now accepts a clarification only if it agrees with
  the unit.
- **A wrong label** — Ørsted's lost-time injury rate was labelled as not reported; the
  extractor found the 2024 value, and checking the page confirmed it.

## Results

### Extraction

| System | KPIs | Correct | Precision when answered | Right page | Cost |
|---|---|---|---|---|---|
| RAG pipeline, all six reports | 84 | 94.0 % | 97.5 % | 93.8 % | $0.043 |
| RAG pipeline, Ørsted + Vestas 2025 | 28 | 89.3 % | 92.6 % | 96.3 % | $0.015 |
| Whole PDF, Ørsted + Vestas 2025 | 28 | 89.3 % | 92.6 % | 92.6 % | $0.623 |

The five remaining errors are three lost-time injury rates that were not found and two
Ørsted 2025 values where the report offers several definitions (FTE vs headcount; which
management level counts).

### Retrieval

One query per KPI, filtered by company and year; timings on a laptop CPU. A passage counts if
it is on a labelled page and contains the labelled number.

| Configuration | Hit@1 | Hit@3 | Hit@10 | MRR@10 | s / query |
|---|---|---|---|---|---|
| PyMuPDF fixed windows · hybrid | 35 % | 55 % | 86 % | 0.49 | 0.1 |
| Docling chunks · hybrid (starting point) | 18 % | 45 % | 79 % | 0.36 | 0.1 |
| + one chunk per table row | 37 % | 70 % | 80 % | 0.53 | 0.1 |
| + section prior | 42 % | 69 % | 83 % | 0.56 | 0.1 |
| + MiniLM reranker (**app / MCP**) | 44 % | 69 % | 83 % | 0.58 | 2.8 |

The extractor combines several queries per KPI: the labelled figure is in the text sent to the
model for **83 % → 94 %** of the KPIs after the improvements.

Takeaways: indexing each table row on its own was the largest gain. Reranking adds little on
this larger set, for a noticeable delay. The simple PyMuPDF baseline still finds slightly more
figures in the top 10, while the Docling pipeline ranks them higher.

### How to read these numbers

- The labels were prepared **with LLM assistance** from the report tables and have not been
  independently reviewed by a person.
- The first extraction run scored **86.6 %** (71 of 82). Unit parsing and two KPIs' search
  queries were then improved, and two missing labels corrected, on these same reports. The
  94 % is therefore a **development-set** figure; performance on unseen companies may differ.
- The whole-PDF baseline covers two of the six reports, to limit cost.
- Where a report gives several definitions, the label records one and notes the alternative.
- The chat has unit tests, but its answers have not been evaluated systematically.

Full tables: [eval/results/summary.md](eval/results/summary.md).

## Project layout

```
app/                 Streamlit app (entry point + one file per page)
config/              companies.yaml (reports), kpis.yaml (KPI catalogue)
data/fx/             ECB exchange rates (committed)
docs/                hpc.md (parsing on the cluster), mcp.md, deploy.md
eval/                ground truth, run_eval.py, results/
scripts/             HPC job scripts, inspect_chunks.py
src/nordicpulse/     ingestion, retrieval, extraction, normalization, mcp_server,
                     agent (chat), evaluation, app helpers
tests/               pytest suite (no GPU, network or API key needed)
```
