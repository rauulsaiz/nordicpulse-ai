"""Long-context baseline: give Claude the WHOLE annual report PDF instead of retrieved chunks.

Answers the question "why not just upload the PDF?" with numbers. For each report the
PDF is uploaded once with the Files API (one report is 31 MB, too large to send inline),
and a single request asks for all KPIs at once with structured outputs. The answers go
through the same checks as the RAG pipeline (the quote must occur on the cited page, the
number in the quote, the unit must parse) and are saved like any other extraction, under
the system name ``{model}__fullpdf``, so eval/run_eval.py and the app compare both.

Run:
    python -m nordicpulse.evaluation.long_context --ids orsted_2025 --dry-run
    python -m nordicpulse.evaluation.long_context --ids orsted_2025
    python -m nordicpulse.evaluation.long_context          # all six reports
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel, Field

from nordicpulse.config import PROCESSED_DIR
from nordicpulse.extraction.extractor import (DEFAULT_MODEL, EXTRACTIONS_DIR,
                                              ExtractionAbort, _reporting_currency, _squash,
                                              cost_usd, make_client, save_report,
                                              value_in_text)
from nordicpulse.extraction.schemas import Checks, Confidence, KPIReport, KPIValue, LLMAnswer
from nordicpulse.ingestion.chunking import report_infos
from nordicpulse.normalization.normalize import load_kpi_defs, normalize_kpi
from nordicpulse.normalization.units import UnitError

log = logging.getLogger("nordicpulse.long_context")

SUFFIX = "__fullpdf"
MAX_TOKENS = 16000
UPLOADS_JSON: Path = EXTRACTIONS_DIR / "_uploaded_files.json"
UPLOAD_TTL_SECONDS = 30 * 24 * 3600
PAGE_TEXT_DIR: Path = PROCESSED_DIR / "pymupdf"
TOKENS_PER_PAGE = (1500, 3000)  # rough range for text + page image, for --dry-run only

SYSTEM_PROMPT = """\
You extract KPIs from the attached annual report.

Rules:
- Return one entry for every KPI requested, in the same order.
- Use the requested financial year, never the comparative prior-year column.
- Use group / consolidated figures, not the parent company's, a segment's or a joint
  venture's, unless the KPI definition says otherwise.
- Copy numbers exactly as printed (no conversion, rescaling or rounding); numbers in
  parentheses are negative. The unit must include scale and currency as stated
  (e.g. "DKK million", "EURm", "tCO2e").
- page is the page number of the PDF file (1 = first page of the file), NOT the page
  number printed in the report's footer.
- source_quote is a short verbatim copy of the text on that page containing the number.
- If a KPI is not stated explicitly, set found=false and leave the value fields null.
"""


class PageAnswer(BaseModel):
    kpi: str = Field(description="KPI name exactly as requested.")
    found: bool
    value: float | None
    unit: str | None
    period: str | None
    definition_as_reported: str | None
    page: int | None = Field(description="PDF page number, 1 = first page of the file.")
    source_quote: str | None
    confidence: Confidence
    notes: str | None


class FullPdfAnswers(BaseModel):
    kpis: list[PageAnswer]


# ------------------------------------------------------------------ PDF upload


def pdf_bytes_for_api(path: Path) -> bytes:
    """The PDF without encryption (some reports are owner-password protected)."""
    import pymupdf

    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            doc.authenticate("")
        if not doc.is_encrypted and not doc.metadata.get("encryption"):
            return path.read_bytes()
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_NONE, garbage=3, deflate=True)


def _load_uploads() -> dict[str, Any]:
    if UPLOADS_JSON.exists():
        return json.loads(UPLOADS_JSON.read_text(encoding="utf-8"))
    return {}


def upload_pdf(client: Any, report_id: str, pdf: Path) -> str:
    """file_id of the report on the Files API, uploading it if not cached or expired."""
    uploads = _load_uploads()
    cached = uploads.get(report_id)
    if cached and cached.get("expires_at", 0) > time.time() + 3600:
        return cached["file_id"]
    data = pdf_bytes_for_api(pdf)
    log.info("uploading %s (%.1f MB) ...", report_id, len(data) / 1e6)
    meta = client.files.upload(file=(f"{report_id}.pdf", data, "application/pdf"),
                               expires_in_seconds=UPLOAD_TTL_SECONDS)
    uploads[report_id] = {"file_id": meta.id, "expires_at": time.time() + UPLOAD_TTL_SECONDS}
    UPLOADS_JSON.parent.mkdir(parents=True, exist_ok=True)
    UPLOADS_JSON.write_text(json.dumps(uploads, indent=1), encoding="utf-8")
    return meta.id


# ------------------------------------------------------------------ answers -> KPIValue


def load_page_texts(report_id: str, root: Path | None = None) -> dict[int, str]:
    path = (root or PAGE_TEXT_DIR) / f"{report_id}.jsonl"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        return {r["page"]: r["text"] for r in map(json.loads, fh)}


def to_kpi_value(a: PageAnswer, info: Any, model: str, pages: dict[int, str],
                 target_currency: str) -> KPIValue:
    answer = LLMAnswer(found=a.found, value=a.value, unit=a.unit, period=a.period,
                       definition_as_reported=a.definition_as_reported,
                       source_chunk_id=None, source_quote=a.source_quote,
                       confidence=a.confidence, notes=a.notes)
    v = KPIValue(kpi=a.kpi, company_id=info.company_id, year=info.year, model=model,
                 answer=answer, source_page_start=a.page, source_page_end=a.page)
    if not (a.found and a.value is not None):
        return v
    checks = Checks(chunk_in_context=a.page in pages)
    if a.source_quote and a.page in pages:
        checks.quote_in_chunk = _squash(a.source_quote) in _squash(pages[a.page])
    if a.source_quote:
        checks.value_in_quote = value_in_text(a.value, a.source_quote)
    if a.unit:
        try:
            norm = normalize_kpi(a.kpi, a.value, a.unit, info.year,
                                 reporting_currency=_reporting_currency(info.company_id),
                                 target_currency=target_currency)
            checks.unit_parsed = True
            v.normalized_value, v.normalized_unit, v.fx_rate = (norm.value, norm.unit,
                                                                norm.fx_rate)
        except (UnitError, LookupError) as exc:
            v.error = f"normalization: {exc}"
    v.checks = checks
    return v


def build_prompt(kpis: list[str], info: Any) -> str:
    defs = load_kpi_defs()
    lines = "\n".join(f"- {k}: {defs[k].label}. {defs[k].description}" for k in kpis)
    return (f"Company: {info.company}\nFinancial year: {info.year}\n\n"
            f"Extract these KPIs from the attached {info.company} Annual Report "
            f"{info.year}:\n{lines}")


# ------------------------------------------------------------------ run


def run(report_ids: Iterable[str] | None = None, kpis: Iterable[str] | None = None,
        model: str = DEFAULT_MODEL, target_currency: str = "EUR", force: bool = False,
        client: Any = None, out_root: Path | None = None,
        raw_dir: Path | None = None, page_root: Path | None = None) -> dict[str, int]:
    """One request per report with the whole PDF. Returns token totals."""
    import anthropic

    from nordicpulse.config import RAW_DIR

    infos, defs = report_infos(), load_kpi_defs()
    ids = list(report_ids or infos)
    names = list(kpis or defs)
    system = model + SUFFIX
    client = client or make_client()
    totals = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
    for rid in ids:
        info = infos[rid]
        out = (out_root or EXTRACTIONS_DIR) / system / f"{rid}.json"
        if out.exists() and not force:
            log.info("%s: already done (use --force to redo)", rid)
            continue
        pdf = (raw_dir or RAW_DIR) / f"{rid}.pdf"
        try:
            file_id = upload_pdf(client, rid, pdf)
            response = client.messages.parse(
                model=model, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": [
                    {"type": "document", "source": {"type": "file", "file_id": file_id}},
                    {"type": "text", "text": build_prompt(names, info)}]}],
                output_format=FullPdfAnswers)
        except anthropic.APIError as exc:
            raise ExtractionAbort(f"{type(exc).__name__}: {exc}") from exc
        usage = response.usage
        totals["calls"] += 1
        totals["input_tokens"] += usage.input_tokens
        totals["output_tokens"] += usage.output_tokens
        if response.stop_reason in ("refusal", "max_tokens") or response.parsed_output is None:
            log.error("%s: no usable answer (stop_reason=%s)", rid, response.stop_reason)
            continue
        pages = load_page_texts(rid, page_root)
        answers = {a.kpi: a for a in response.parsed_output.kpis if a.kpi in defs}
        values: dict[str, KPIValue] = {}
        share_in = usage.input_tokens // max(1, len(names))
        share_out = usage.output_tokens // max(1, len(names))
        for name in names:
            a = answers.get(name)
            v = (to_kpi_value(a, info, system, pages, target_currency) if a else
                 KPIValue(kpi=name, company_id=info.company_id, year=info.year, model=system,
                          error="KPI missing from the answer"))
            v.input_tokens, v.output_tokens = share_in, share_out  # one call, split evenly
            values[name] = v
        save_report(KPIReport(report_id=rid, company_id=info.company_id, company=info.company,
                              year=info.year, model=system, target_currency=target_currency,
                              kpis=values), out)
        n_found = sum(v.found for v in values.values())
        n_ok = sum(v.found and v.checks.passed for v in values.values())
        log.info("%s: %d/%d found, %d verified, %s input tokens", rid, n_found, len(names),
                 n_ok, f"{usage.input_tokens:,}")
    return totals


def dry_run(report_ids: Iterable[str] | None, model: str, raw_dir: Path | None = None) -> None:
    import pymupdf

    from nordicpulse.config import RAW_DIR

    infos = report_infos()
    lo = hi = 0
    for rid in report_ids or infos:
        pdf = (raw_dir or RAW_DIR) / f"{rid}.pdf"
        with pymupdf.open(pdf) as doc:
            n = doc.page_count
        lo += n * TOKENS_PER_PAGE[0]
        hi += n * TOKENS_PER_PAGE[1]
        print(f"{rid:20s} {n:4d} pages  {pdf.stat().st_size / 1e6:5.1f} MB")
    print(f"~{lo:,}-{hi:,} input tokens in total (rough estimate: text + page images).")
    c_lo = cost_usd(model, lo, 0, prompt_tokens_per_call=10**9)  # every call is a long prompt
    c_hi = cost_usd(model, hi, 0, prompt_tokens_per_call=10**9)
    if c_lo is not None:
        print(f"~${c_lo:.2f}-${c_hi:.2f} input cost with {model} (long-prompt price tier).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-context baseline: whole PDF to Claude.")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--kpis", nargs="+")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--target-currency", default="EUR")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("httpx", "httpx2", "anthropic"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if args.dry_run:
        dry_run(args.ids, args.model)
        return
    try:
        t = run(args.ids, args.kpis, args.model, args.target_currency, args.force)
    except ExtractionAbort as exc:
        sys.exit(f"ERROR: API call failed: {exc}\nCheck ANTHROPIC_API_KEY in .env and your "
                 f"credit balance.")
    cost = cost_usd(args.model, t["input_tokens"], t["output_tokens"],
                    t["input_tokens"] // t["calls"] if t["calls"] else None)
    print(f"{t['calls']} calls, {t['input_tokens']:,} input + {t['output_tokens']:,} output "
          f"tokens" + (f" = ${cost:.4f}" if cost is not None else ""))


if __name__ == "__main__":
    main()
