"""LLM-based extraction of financial and ESG KPIs into validated KPIReport objects.

For each (report, KPI) pair:

1. retrieve the most relevant chunks of that report (hybrid search, plus a table-only
   search, since most figures sit in tables);
2. ask Claude for the value with structured outputs (``messages.parse`` +
   ``LLMAnswer``), so the reply always has the same fields: value, unit, chunk id,
   verbatim quote, confidence;
3. verify the answer deterministically: the chunk was in the context, the quote occurs in
   that chunk, the number occurs in the quote, the unit can be normalized;
4. normalize the value (canonical unit, target currency with ECB rates).

Results go to ``data/processed/extractions/{model}/{report_id}.json``. Already extracted
KPIs are skipped unless ``--force``, so a run can be resumed without paying twice.

Run:
    python -m nordicpulse.extraction.extractor --ids orsted_2025 --kpis scope1_emissions --dry-run
    python -m nordicpulse.extraction.extractor --ids orsted_2025 --kpis scope1_emissions revenue
    python -m nordicpulse.extraction.extractor            # all reports, all KPIs

``--dry-run`` prints the prompt and an approximate token count without calling the API.
The API key is read from ANTHROPIC_API_KEY (environment or the project's .env file).
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from nordicpulse.config import PROCESSED_DIR, PROJECT_ROOT, load_companies
from nordicpulse.extraction.schemas import Checks, KPIReport, KPIValue, LLMAnswer
from nordicpulse.ingestion.chunking import ReportInfo, report_infos
from nordicpulse.normalization.normalize import KpiDef, load_kpi_defs, normalize_kpi
from nordicpulse.normalization.units import UnitError

log = logging.getLogger("nordicpulse.extraction")

DEFAULT_MODEL = "claude-haiku-5-5"
EXTRACTIONS_DIR: Path = PROCESSED_DIR / "extractions"
K_PER_QUERY = 3
K_GENERAL = 5
K_TABLES = 3
MAX_CONTEXT_CHUNKS = 12
MAX_TOKENS = 8000  # room for adaptive thinking + the short JSON answer

# USD per million tokens (input, output), Claude API list prices, November 2026.
# Prompts are far below Haiku's 100K-token price threshold. Thinking is billed as output.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
# Haiku 5.5 bills prompts above 100K tokens at a higher rate (input, output per 1M).
LONG_PROMPT_PRICES: dict[str, tuple[int, float, float]] = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int,
             prompt_tokens_per_call: int | None = None) -> float | None:
    """List-price cost; ``prompt_tokens_per_call`` selects the long-prompt tier if any."""
    if model not in PRICES:
        return None
    p_in, p_out = PRICES[model]
    tier = LONG_PROMPT_PRICES.get(model)
    if tier and prompt_tokens_per_call is not None and prompt_tokens_per_call > tier[0]:
        p_in, p_out = tier[1], tier[2]
    return (input_tokens * p_in + output_tokens * p_out) / 1e6

SYSTEM_PROMPT = """\
You extract one KPI at a time from excerpts of a company's annual report.

Rules:
- Use only the excerpts provided. Each excerpt has an id, page range, type and section.
- Return the value for the requested financial year. Tables usually show several years
  side by side: read the column headers and take the requested year, never the
  comparative prior-year column.
- Return the group / consolidated total, not a segment, region or quarter, unless the KPI
  definition says otherwise.
- Copy the number exactly as printed. Do not convert units, rescale or round. Write
  numbers in parentheses as negative values.
- The unit must include scale and currency as stated, taking them from the table header
  or caption when the cell has none (e.g. "DKK million", "EURm", "tCO2e", "GWh", "%").
- source_quote must be copied verbatim from the excerpt that contains the number (the
  table row or sentence), and source_chunk_id must be that excerpt's id.
- Do not derive or calculate the KPI from other figures. If it is not stated explicitly,
  set found=false, leave the value fields null and explain briefly in notes.
- Use notes for ambiguities: restated figures, headcount vs FTE, location- vs
  market-based Scope 2, different definitions.
"""


# ------------------------------------------------------------------ interfaces


class SearchFn(Protocol):
    def __call__(self, query: str, k: int, company_id: str, year: int,
                 chunk_type: str | None) -> list[Any]: ...


def retriever_search(retriever: Any = None, **options: Any) -> SearchFn:
    """Search function backed by the retriever (default: the Docling chunks) with the
    project's default search configuration (hybrid.DEFAULT_SEARCH); ``options`` override
    it, e.g. ``include_rows=False`` or ``rerank=None`` for ablations."""
    from nordicpulse.retrieval.hybrid import DEFAULT_SEARCH, Retriever

    if retriever is None:
        retriever = Retriever.load("docling")
    config = {**DEFAULT_SEARCH, **options}

    def search(query: str, k: int, company_id: str, year: int,
               chunk_type: str | None) -> list[Any]:
        hits = retriever.search(query, k=k, company_id=company_id, year=year,
                                chunk_type=chunk_type, **config)
        return [h.chunk for h in hits]

    return search


def make_client() -> Any:
    """Anthropic client; ANTHROPIC_API_KEY may come from the project's .env file."""
    import anthropic

    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass
    return anthropic.Anthropic()


class ExtractionAbort(RuntimeError):
    """An API problem that affects every call (auth, credit, model name, network)."""


# ------------------------------------------------------------------ context + prompt


def build_query(kd: KpiDef) -> str:
    return f"{kd.label}. {kd.description}"


def retrieve_context(search: SearchFn, kd: KpiDef, info: ReportInfo) -> list[Any]:
    """Context for one KPI, without duplicates, at most MAX_CONTEXT_CHUNKS:

    1. the KPI's own queries from kpis.yaml (report wording: "consolidated balance sheet",
       "financial key figures"), tables only, K_PER_QUERY each;
    2. the label + description query: general hybrid hits and table hits.
    """
    plan: list[tuple[str, str | None, int]] = [(q, "table", K_PER_QUERY) for q in kd.queries]
    plan += [(build_query(kd), None, K_GENERAL), (build_query(kd), "table", K_TABLES)]
    chunks: list[Any] = []
    seen: set[str] = set()
    for query, chunk_type, k in plan:
        for c in search(query, k=k, company_id=info.company_id, year=info.year,
                        chunk_type=chunk_type):
            if c.chunk_id not in seen and len(chunks) < MAX_CONTEXT_CHUNKS:
                seen.add(c.chunk_id)
                chunks.append(c)
    return chunks


def _pages(c: Any) -> str:
    if c.page_start is None:
        return "?"
    return str(c.page_start) if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"


def build_user_prompt(kd: KpiDef, info: ReportInfo, chunks: Sequence[Any]) -> str:
    excerpts = "\n\n".join(
        f'<excerpt id="{c.chunk_id}" pages="{_pages(c)}" type="{c.chunk_type}">\n'
        f"{c.text}\n</excerpt>" for c in chunks)
    return (f"Company: {info.company}\nFinancial year: {info.year}\n"
            f"KPI: {kd.name} ({kd.label})\nDefinition: {kd.description}\n\n"
            f"Excerpts from the {info.company} Annual Report {info.year}:\n\n{excerpts}")


def approx_tokens(text: str) -> int:
    """Rough token estimate (about 4 characters per token for English text)."""
    return math.ceil(len(text) / 4)


# ------------------------------------------------------------------ verification


_NUM_RE = re.compile(r"\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?|\(?-?\d+(?:\.\d+)?\)?")


def numbers_in(text: str) -> list[float]:
    """Numbers written in English report style: 1,234.5  (1,234)  -12  45.5"""
    out = []
    for m in _NUM_RE.finditer(text):
        s = m.group()
        negative = s.startswith("(") and s.endswith(")") or s.lstrip("(").startswith("-")
        s = s.strip("()").lstrip("-").replace(",", "")
        try:
            v = float(s)
        except ValueError:
            continue
        out.append(-v if negative else v)
    return out


def value_in_text(value: float, text: str) -> bool:
    """True if ``value`` (sign ignored) is written in ``text``."""
    return any(math.isclose(abs(n), abs(value), rel_tol=1e-9, abs_tol=1e-9)
               for n in numbers_in(text))


def _squash(text: str) -> str:
    """Lower-case, no table pipes, single spaces: for whitespace-insensitive matching."""
    return " ".join(text.replace("|", " ").lower().split())


def verify(answer: LLMAnswer, chunks: Sequence[Any]) -> tuple[Checks, Any | None]:
    """Deterministic checks of an answer against the excerpts that were sent."""
    checks = Checks()
    source = next((c for c in chunks if c.chunk_id == answer.source_chunk_id), None)
    checks.chunk_in_context = source is not None
    if source is not None and answer.source_quote:
        checks.quote_in_chunk = _squash(answer.source_quote) in _squash(source.text)
    if answer.value is not None and answer.source_quote:
        checks.value_in_quote = value_in_text(answer.value, answer.source_quote)
    return checks, source


# ------------------------------------------------------------------ extraction


@dataclass
class RunStats:
    calls: int = 0
    skipped: int = 0
    found: int = 0
    verified: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)

    def cost_usd(self, model: str) -> float | None:
        per_call = self.input_tokens // self.calls if self.calls else None
        return cost_usd(model, self.input_tokens, self.output_tokens, per_call)


def _reporting_currency(company_id: str) -> str | None:
    return next((c.get("reporting_currency") for c in load_companies()
                 if c["id"] == company_id), None)


def extract_one(client: Any, search: SearchFn, kd: KpiDef, info: ReportInfo,
                model: str = DEFAULT_MODEL, target_currency: str = "EUR",
                effort: str | None = None) -> KPIValue:
    """Retrieve, ask the LLM, verify and normalize one KPI of one report."""
    import anthropic

    chunks = retrieve_context(search, kd, info)
    result = KPIValue(kpi=kd.name, company_id=info.company_id, year=info.year, model=model,
                      retrieved_chunk_ids=[c.chunk_id for c in chunks])
    if not chunks:
        result.error = "no chunks retrieved"
        return result

    kwargs: dict[str, Any] = dict(
        model=model, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_prompt(kd, info, chunks)}],
        output_format=LLMAnswer)
    if effort:
        kwargs["output_config"] = {"effort": effort}
    try:
        response = client.messages.parse(**kwargs)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
            anthropic.NotFoundError, anthropic.BadRequestError,
            anthropic.RateLimitError, anthropic.APIConnectionError) as exc:
        # Same failure would hit every remaining call (key, credit, model id, network).
        raise ExtractionAbort(f"{type(exc).__name__}: {exc}") from exc
    except anthropic.APIStatusError as exc:  # 5xx after the SDK's own retries
        result.error = f"{type(exc).__name__}: {exc}"
        return result

    usage = getattr(response, "usage", None)
    result.input_tokens = getattr(usage, "input_tokens", 0) or 0
    result.output_tokens = getattr(usage, "output_tokens", 0) or 0
    if response.stop_reason == "refusal":
        result.error = "model refused the request"
        return result
    if response.stop_reason == "max_tokens":
        result.error = f"answer cut off at max_tokens={MAX_TOKENS}"
        return result
    answer = response.parsed_output
    if answer is None:
        result.error = "no parsed output"
        return result
    result.answer = answer
    if not answer.found or answer.value is None:
        return result

    checks, source = verify(answer, chunks)
    if source is not None:
        result.source_page_start, result.source_page_end = source.page_start, source.page_end
    result.checks = checks
    apply_normalization(result, kd, info, target_currency)
    return result


def apply_normalization(result: KPIValue, kd: KpiDef, info: ReportInfo,
                        target_currency: str) -> None:
    """Fill the normalized value of a found answer (or a normalization error) in place."""
    answer = result.answer
    result.normalized_value = result.normalized_unit = result.fx_rate = None
    result.checks.unit_parsed = False
    if result.error and result.error.startswith("normalization:"):
        result.error = None
    if answer is None or not answer.found or answer.value is None or not answer.unit:
        return
    try:
        norm = normalize_kpi(kd.name, answer.value, answer.unit, info.year,
                             reporting_currency=_reporting_currency(info.company_id),
                             target_currency=target_currency)
    except (UnitError, LookupError) as exc:
        result.error = f"normalization: {exc}"
        return
    result.checks.unit_parsed = True
    result.normalized_value = norm.value
    result.normalized_unit = norm.unit
    result.fx_rate = norm.fx_rate


def renormalize(model: str = DEFAULT_MODEL, out_root: Path | None = None) -> list[str]:
    """Re-run unit/FX normalization on saved extractions (no API calls), e.g. after the
    unit parser learned a new spelling. Returns the remaining normalization errors."""
    infos, defs = report_infos(), load_kpi_defs()
    errors: list[str] = []
    for rid, info in infos.items():
        path = output_path(model, rid, out_root)
        report = load_report(path)
        if report is None:
            continue
        for name, value in report.kpis.items():
            if name in defs:
                apply_normalization(value, defs[name], info, report.target_currency)
                if value.error:
                    errors.append(f"{rid}/{name}: {value.error}")
        save_report(report, path)
    return errors


def output_path(model: str, report_id: str, root: Path | None = None) -> Path:
    return (root or EXTRACTIONS_DIR) / model / f"{report_id}.json"


def load_report(path: Path) -> KPIReport | None:
    if not path.exists():
        return None
    return KPIReport.model_validate_json(path.read_text(encoding="utf-8"))


def save_report(report: KPIReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(report.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(path)


def run(report_ids: Iterable[str] | None = None, kpis: Iterable[str] | None = None,
        model: str = DEFAULT_MODEL, target_currency: str = "EUR", effort: str | None = None,
        force: bool = False, client: Any = None, search: SearchFn | None = None,
        out_root: Path | None = None) -> RunStats:
    """Extract KPIs for reports, saving after every KPI (so an abort loses nothing)."""
    infos = report_infos()
    defs = load_kpi_defs()
    ids = list(report_ids or infos)
    names = list(kpis or defs)
    for rid in ids:
        if rid not in infos:
            raise ValueError(f"unknown report id {rid!r}; available: {list(infos)}")
    for name in names:
        if name not in defs:
            raise ValueError(f"unknown KPI {name!r}; available: {list(defs)}")

    search = search or retriever_search()
    client = client or make_client()
    stats = RunStats()
    for rid in ids:
        info = infos[rid]
        path = output_path(model, rid, out_root)
        report = load_report(path) or KPIReport(
            report_id=rid, company_id=info.company_id, company=info.company, year=info.year,
            model=model, target_currency=target_currency, kpis={})
        for name in names:
            old = report.kpis.get(name)
            if old is not None and old.error is None and not force:
                stats.skipped += 1
                continue
            try:
                value = extract_one(client, search, defs[name], info, model,
                                    target_currency, effort)
            except ExtractionAbort:
                save_report(report, path)
                raise
            stats.calls += 1
            stats.input_tokens += value.input_tokens
            stats.output_tokens += value.output_tokens
            stats.found += value.found
            stats.verified += value.found and value.checks.passed
            if value.error:
                stats.errors.append(f"{rid}/{name}: {value.error}")
            report.kpis[name] = value
            save_report(report, path)
            log.info("%s %-24s %s", rid, name, describe(value))
    return stats


def describe(v: KPIValue) -> str:
    if v.error and not v.found:
        return f"ERROR {v.error}"
    if not v.found:
        return "not found" + (f" ({v.answer.notes})" if v.answer and v.answer.notes else "")
    a = v.answer
    assert a is not None
    flag = "verified" if v.checks.passed else f"CHECK {v.checks.model_dump()}"
    norm = (f" -> {v.normalized_value:,.2f} {v.normalized_unit}"
            if v.normalized_value is not None else "")
    return f"{a.value:,} {a.unit} (p. {v.source_page_start}){norm} [{a.confidence}, {flag}]"


def dry_run(report_ids: Iterable[str] | None, kpis: Iterable[str] | None, model: str,
            search: SearchFn | None = None, show: int = 1) -> None:
    """Print the first prompt(s) and the approximate input tokens of the full run."""
    infos, defs = report_infos(), load_kpi_defs()
    search = search or retriever_search()
    total, n = approx_tokens(SYSTEM_PROMPT), 0
    for rid in report_ids or infos:
        for name in kpis or defs:
            prompt = build_user_prompt(defs[name], infos[rid],
                                       retrieve_context(search, defs[name], infos[rid]))
            if n < show:
                print("=" * 88 + f"\nSYSTEM:\n{SYSTEM_PROMPT}\nUSER:\n{prompt}\n" + "=" * 88)
            total += approx_tokens(SYSTEM_PROMPT) + approx_tokens(prompt)
            n += 1
    print(f"{n} calls, ~{total:,} input tokens in total (approximate, plus thinking/output).")
    if model in PRICES:
        print(f"~${total * PRICES[model][0] / 1e6:.3f} input cost with {model}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract KPIs from the annual reports "
                                                 "with Claude.")
    parser.add_argument("--ids", nargs="+", help="report ids, e.g. orsted_2025 (default: all)")
    parser.add_argument("--kpis", nargs="+", help="KPI names from config/kpis.yaml "
                                                  "(default: all)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--target-currency", default="EUR")
    parser.add_argument("--force", action="store_true", help="re-extract existing KPIs")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the prompt and token estimate, no API call")
    parser.add_argument("--renormalize", action="store_true",
                        help="redo unit/FX normalization of saved extractions, no API call")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("httpx", "httpx2", "sentence_transformers", "anthropic"):
        logging.getLogger(name).setLevel(logging.WARNING)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    if args.dry_run:
        dry_run(args.ids, args.kpis, args.model)
        return
    if args.renormalize:
        errors = renormalize(args.model)
        print(f"Re-normalized saved extractions of {args.model}; "
              f"{len(errors)} normalization error(s) left.")
        for err in errors:
            print(f"  error: {err}")
        return
    try:
        stats = run(args.ids, args.kpis, args.model, args.target_currency, args.effort,
                    args.force)
    except ExtractionAbort as exc:
        sys.exit(f"ERROR: API call failed, run stopped (results so far are saved): {exc}\n"
                 f"Check ANTHROPIC_API_KEY in .env, your credit balance and the model id.")
    cost = stats.cost_usd(args.model)
    print(f"\n{stats.calls} calls ({stats.skipped} skipped, already extracted): "
          f"{stats.found} found, {stats.verified} verified; "
          f"{stats.input_tokens:,} input + {stats.output_tokens:,} output tokens"
          + (f" = ${cost:.4f}" if cost is not None else ""))
    for err in stats.errors:
        print(f"  error: {err}")


if __name__ == "__main__":
    main()
