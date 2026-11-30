# NordicPulse MCP server

The MCP server (`src/nordicpulse/mcp_server/server.py`) exposes the annual reports as
tools that an AI assistant can discover and call: Claude Code, Claude Desktop, or the
project's own agent later.

## Tools

| Tool | What it does |
|---|---|
| `list_reports` | Companies, years and reporting currencies available |
| `list_kpis` | KPI catalogue from `config/kpis.yaml` |
| `search_filings` | Hybrid (dense + BM25) search over the chunks, filters: company, year, text/table |
| `read_pages` | Plain text of up to 3 report pages, to read a hit in context |
| `normalize_kpi_value` | Reported value + unit -> canonical unit (million currency, tCO2e, MWh), optional currency conversion |
| `convert_currency` | ECB reference rates, yearly average or year end |
| `list_ratios` | Ratios and their formulas |
| `calculate_financial_ratio` | Exact ratio from KPI values (no LLM arithmetic) |

All tools are read-only. Expected failures (unknown company, unit, page range, missing FX
rate) are returned to the model as tool errors with an explanation so it can retry.
LLM-based KPI extraction will be added as a tool when the extraction module exists.

## Prerequisites

1. Chunks: `python -m nordicpulse.ingestion.chunking`
2. Search index: `python -m nordicpulse.retrieval.index --source docling`
3. FX rates (committed in `data/fx/ecb_eur_rates.csv`; to refresh):
   `python -m nordicpulse.normalization.currency --download --start 2023 --end 2025`

Without the index, every tool except `search_filings` still works.

## Use it from Claude Code

The repository contains a project-scoped `.mcp.json` that starts the server with the
project virtual environment (Windows path `.venv/Scripts/python.exe`; on Linux/macOS use
`.venv/bin/python`). Open the repository in Claude Code, approve the `nordicpulse` server
when asked, and check it with `/mcp`. Then ask, for example:

> Using the nordicpulse tools, what were Ørsted's Scope 1 emissions in 2025? Cite the page.

## Run it by hand

```
python -m nordicpulse.mcp_server.server
```

It speaks MCP over stdio (stdin/stdout), so it waits silently for a client; logs go to
stderr. Stop it with Ctrl+C.

## Tests

`tests/test_mcp_server.py` calls the tools through the MCP layer (`list_tools`,
`call_tool`) with a fake retriever; `tests/test_normalization.py` covers units, FX,
KPI normalization and ratios.
