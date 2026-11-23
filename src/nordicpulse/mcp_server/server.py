"""NordicPulse MCP server: the annual reports as tools for an AI assistant.

The Model Context Protocol (MCP) lets an assistant (Claude Code, Claude Desktop, or our
own agent later) discover these tools and call them. Each tool is a plain Python function;
its signature and docstring become the tool schema and description the model reads.

Tools
    list_reports              companies, years and currencies available
    list_kpis                 the KPI catalogue (config/kpis.yaml)
    search_filings            hybrid search over the report chunks (with filters)
    read_pages                full text of report pages, to check a search hit in context
    normalize_kpi_value       unit + currency normalization of a reported value
    convert_currency          ECB-rate currency conversion
    list_ratios               available ratios and their formulas
    calculate_financial_ratio exact ratio from KPI values (no LLM arithmetic)
    compare_values            difference, % difference and ratio between values

LLM-based KPI extraction will be added as a tool once the extraction module exists.

Run (stdio transport, which is how MCP clients start it):
    python -m nordicpulse.mcp_server.server
Register with Claude Code: see docs/mcp.md.
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from functools import lru_cache
from typing import Any, Callable, Literal, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from nordicpulse.config import PROCESSED_DIR, load_companies
from nordicpulse.ingestion.chunking import ReportInfo, report_infos
from nordicpulse.normalization.currency import FxBasis, default_rates
from nordicpulse.normalization.normalize import load_kpi_defs, normalize_kpi
from nordicpulse.normalization.ratios import RATIOS, calculate_ratio
from nordicpulse.normalization.ratios import compare_values as compare

# stdout carries the MCP protocol: all logging must go to stderr.
logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("nordicpulse.mcp")

PYMUPDF_DIR = PROCESSED_DIR / "pymupdf"
MAX_PAGES_PER_READ = 3
MAX_K = 20

INSTRUCTIONS = """\
Tools over the annual reports of Novo Nordisk, Ørsted and Vestas (2024 and 2025).
Workflow for a KPI question: search_filings (filter by company and year; chunk_type="table"
for financial statement figures; the "financial key figures" table is a good source) ->
if needed read_pages around the hit -> quote the value with its page ->
normalize_kpi_value / convert_currency to compare companies -> calculate_financial_ratio
for ratios, compare_values for differences between companies or years.
Use group (consolidated) figures: each result's section says whether it belongs to the
"Consolidated financial statements" or the "Parent company financial statements"; do not
use parent-company, segment or joint-venture figures for group KPIs.
Always cite company, year and page. Never compute ratios, differences, percentages or
currency conversions yourself: use the tools."""

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False,
                            idempotent_hint=True, open_world_hint=False)

server = MCPServer(name="nordicpulse", instructions=INSTRUCTIONS)

F = TypeVar("F", bound=Callable[..., Any])


def user_errors(fn: F) -> F:
    """Report expected failures (bad company, unit, page range, missing FX rate, ...) to
    the model as tool errors with their message, so it can correct the call. In MCP 2.x
    any other exception is treated as a crash and its text is not shown to the model."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (ValueError, LookupError, FileNotFoundError) as exc:
            # UnitError, RatioError (ValueError) and FxError (LookupError) included.
            raise ToolError(str(exc)) from exc

    return wrapper  # type: ignore[return-value]


# ------------------------------------------------------------------ helpers


def _fold(text: str) -> str:
    """Lower-case and fold Danish letters, so "Ørsted" and "orsted" match."""
    text = text.strip().lower()
    for a, b in (("ø", "o"), ("æ", "ae"), ("å", "a"), (" ", "_"), ("-", "_")):
        text = text.replace(a, b)
    return text


@lru_cache(maxsize=1)
def _company_index() -> dict[str, dict[str, Any]]:
    """Folded company id and name -> company dict from companies.yaml."""
    index: dict[str, dict[str, Any]] = {}
    for company in load_companies():
        index[_fold(company["id"])] = company
        index[_fold(company["name"])] = company
    return index


def resolve_company(company: str) -> str:
    """Company id for an id or name ("Ørsted", "orsted", "Novo Nordisk")."""
    match = _company_index().get(_fold(company))
    if match is None:
        names = sorted({c["name"] for c in _company_index().values()})
        raise ValueError(f"unknown company {company!r}; available: {names}")
    return match["id"]


def _report(company: str, year: int) -> ReportInfo:
    rid = f"{resolve_company(company)}_{year}"
    infos = report_infos()
    if rid not in infos:
        years = sorted({i.year for i in infos.values()})
        raise ValueError(f"no {year} report for {company}; available years: {years}")
    return infos[rid]


_retriever: Any = None


def get_retriever() -> Any:
    """The hybrid retriever, loaded on first use (loads the embedding model)."""
    global _retriever
    if _retriever is None:
        from nordicpulse.retrieval.hybrid import Retriever

        log.info("loading retriever (docling chunks + indexes) ...")
        _retriever = Retriever.load("docling")
    return _retriever


# ------------------------------------------------------------------ tools


@server.tool(annotations=READ_ONLY)
@user_errors
def list_reports() -> list[dict[str, Any]]:
    """List the annual reports that can be searched: company id and name, year and the
    currency the company reports in."""
    currency = {c["id"]: c.get("reporting_currency") for c in load_companies()}
    return [{"report_id": i.report_id, "company_id": i.company_id, "company": i.company,
             "year": i.year, "reporting_currency": currency.get(i.company_id)}
            for i in report_infos().values()]


@server.tool(annotations=READ_ONLY)
@user_errors
def list_kpis() -> list[dict[str, Any]]:
    """List the KPIs the project tracks: name, label, category, dimension (money,
    emissions, energy, percent, count, rate) and what exactly each one means."""
    return [{"name": k.name, "label": k.label, "category": k.category,
             "dimension": k.dimension, "fx_basis": k.fx_basis, "description": k.description}
            for k in load_kpi_defs().values()]


@server.tool(annotations=READ_ONLY)
@user_errors
def search_filings(query: str, company: str | None = None, year: int | None = None,
                   chunk_type: Literal["text", "table"] | None = None, k: int = 5,
                   method: Literal["hybrid", "dense", "bm25"] = "hybrid") -> list[dict[str, Any]]:
    """Search the annual reports and return the most relevant passages (chunks).

    Write the query in English, using the words a report would use (e.g. "Scope 1
    greenhouse gas emissions", "revenue net sales income statement"). Filter by company
    (id or name) and year whenever the question names them. Use chunk_type="table" for
    figures from financial statements or ESG data tables; results of type "row" are single
    table rows ("Revenue — 2025: 73,244 | 2024: 71,034 (DKKm)"). Each result has the
    company, year, page range, section and the chunk text; cite the page when you use it.
    """
    from nordicpulse.retrieval.hybrid import INTERACTIVE_SEARCH

    company_id = resolve_company(company) if company else None
    k = max(1, min(k, MAX_K))
    results = get_retriever().search(query, k=k, company_id=company_id, year=year,
                                     chunk_type=chunk_type,
                                     **{**INTERACTIVE_SEARCH, "method": method})
    return [{"rank": r.rank, "score": round(r.score, 4), "chunk_id": r.chunk.chunk_id,
             "company": r.chunk.company, "year": r.chunk.year,
             "page_start": r.chunk.page_start, "page_end": r.chunk.page_end,
             "chunk_type": r.chunk.chunk_type, "section": r.chunk.section_path,
             "text": r.chunk.text} for r in results]


@server.tool(annotations=READ_ONLY)
@user_errors
def read_pages(company: str, year: int, page_start: int,
               page_end: int | None = None) -> list[dict[str, Any]]:
    """Return the plain text of report pages (at most 3 at a time), e.g. to read the
    context around a search result. Pages are numbered from 1 as in the PDF file."""
    info = _report(company, year)
    page_end = page_end or page_start
    if page_end < page_start:
        raise ValueError("page_end must be >= page_start")
    if page_end - page_start + 1 > MAX_PAGES_PER_READ:
        raise ValueError(f"read at most {MAX_PAGES_PER_READ} pages per call")
    path = PYMUPDF_DIR / f"{info.report_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"page texts for {info.report_id} not found ({path})")
    pages = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if page_start <= rec["page"] <= page_end:
                pages.append({"page": rec["page"], "text": rec["text"]})
    if not pages:
        raise ValueError(f"{info.report_id} has no pages {page_start}-{page_end}")
    return pages


@server.tool(annotations=READ_ONLY)
@user_errors
def normalize_kpi_value(kpi: str, value: float, unit: str, year: int,
                        company: str | None = None,
                        target_currency: str | None = None) -> dict[str, Any]:
    """Normalize a value as reported in a report to the project's canonical unit:
    money -> millions (optionally converted to target_currency with ECB rates: yearly
    average for flows, year-end for balance-sheet items), emissions -> tCO2e,
    energy -> MWh. Example (illustrative): kpi="revenue", value=12.5, unit="DKK bn",
    year=2024, target_currency="EUR". If the unit has no currency ("million"), pass the company
    so its reporting currency is used."""
    reporting_currency = None
    if company:
        cid = resolve_company(company)
        reporting_currency = next(c.get("reporting_currency") for c in load_companies()
                                  if c["id"] == cid)
    return normalize_kpi(kpi, value, unit, year, reporting_currency=reporting_currency,
                         target_currency=target_currency).as_dict()


@server.tool(annotations=READ_ONLY)
@user_errors
def convert_currency(amount: float, from_currency: str, to_currency: str, year: int,
                     basis: FxBasis = "average") -> dict[str, Any]:
    """Convert an amount between EUR, DKK, USD, SEK, NOK and GBP with ECB reference
    rates for the given year. basis="average" (mean of the year, for income-statement
    flows) or "year_end" (31 December, for balance-sheet items)."""
    converted, rate = default_rates().convert(amount, from_currency, to_currency, year, basis)
    return {"amount": amount, "from_currency": from_currency.upper(),
            "to_currency": to_currency.upper(), "year": year, "basis": basis,
            "rate": rate, "converted": converted, "source": "ECB euro reference rates"}


@server.tool(annotations=READ_ONLY)
@user_errors
def list_ratios() -> list[dict[str, Any]]:
    """List the ratios calculate_financial_ratio can compute, with formulas and units."""
    return [{"name": r.name, "label": r.label, "formula": r.formula, "inputs": list(r.inputs),
             "unit": r.unit, "note": r.note} for r in RATIOS.values()]


@server.tool(annotations=READ_ONLY)
@user_errors
def calculate_financial_ratio(ratio: str, values: dict[str, float],
                              currency: str | None = None) -> dict[str, Any]:
    """Compute a ratio exactly from KPI values, e.g. ratio="ebit_margin",
    values={"ebit": 120.0, "revenue": 400.0} (illustrative numbers). Money values must be in the same currency
    and scale (normalize them first); pass that currency for ratios whose unit depends on
    it (carbon_intensity, revenue_per_employee). See list_ratios for names and inputs."""
    return calculate_ratio(ratio, values, currency=currency).__dict__


@server.tool(annotations=READ_ONLY)
@user_errors
def compare_values(values: dict[str, float], base: str | None = None,
                   unit: str | None = None) -> dict[str, Any]:
    """Compare two or more values that are in the SAME unit and currency (normalize or
    convert them first), e.g. values={"Vestas": 18000.0, "Ørsted": 9500.0} (illustrative),
    base="Ørsted". Returns, for each label, its rank (1 = largest), the difference from
    the base value, the percentage difference and the ratio to the base. Use this instead
    of computing differences or percentages yourself."""
    rows = compare(values, base)
    return {"unit": unit, "base": base or next(iter(values)),
            "comparisons": [r.__dict__ for r in rows]}


def main() -> None:
    """Start the server on stdio (the transport MCP clients use for local servers)."""
    server.run("stdio")


if __name__ == "__main__":
    main()
