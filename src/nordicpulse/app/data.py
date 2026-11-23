"""Data access for the Streamlit app, kept free of Streamlit so it can be unit-tested.

Everything is read from the project's own outputs:
    data/processed/processing_summary.csv          parsing (pages, tables)
    data/processed/chunks/docling/stats.csv         chunking
    indexes/docling/meta.json                       search index
    data/processed/extractions/{model}/{id}.json    LLM-extracted KPIs
    data/raw/{id}.pdf                               the reports (page images)
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from nordicpulse.config import INDEXES_DIR, PROCESSED_DIR, RAW_DIR, load_companies
from nordicpulse.extraction.extractor import EXTRACTIONS_DIR
from nordicpulse.extraction.schemas import KPIReport
from nordicpulse.ingestion.chunking import CHUNKS_DIR, HEADER_SEP, report_infos
from nordicpulse.normalization.normalize import load_kpi_defs

# One fixed colour per company (identity never depends on rank or filters). The first
# three slots of a colour-blind-validated categorical palette, with separate steps for
# light and dark backgrounds.
COMPANY_ORDER = ["novo_nordisk", "orsted", "vestas"]
COMPANY_COLORS = {
    "light": {"novo_nordisk": "#2a78d6", "orsted": "#eb6834", "vestas": "#1baf7a"},
    "dark": {"novo_nordisk": "#3987e5", "orsted": "#d95926", "vestas": "#199e70"},
}


def company_names() -> dict[str, str]:
    return {c["id"]: c["name"] for c in load_companies()}


def reporting_currencies() -> dict[str, str]:
    return {c["id"]: c.get("reporting_currency", "") for c in load_companies()}


# ------------------------------------------------------------------ overview


@dataclass(frozen=True)
class OverviewStats:
    n_companies: int
    n_reports: int
    n_pages: int
    n_tables: int
    n_chunks: int
    n_table_chunks: int
    n_kpis: int
    index_ready: bool
    embedding_model: str | None
    per_report: pd.DataFrame  # report_id, company, year, pages, tables, chunks, table_chunks


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def overview_stats(processed: Path | None = None, indexes: Path | None = None) -> OverviewStats:
    processed = processed or PROCESSED_DIR
    indexes = indexes or INDEXES_DIR
    parse = {r["id"]: r for r in _read_csv(processed / "processing_summary.csv")}
    chunks = {r["id"]: r for r in _read_csv(processed / "chunks" / "docling" / "stats.csv")}
    infos = report_infos()
    rows = []
    for rid, info in infos.items():
        p, c = parse.get(rid, {}), chunks.get(rid, {})
        rows.append({"report_id": rid, "company_id": info.company_id, "company": info.company,
                     "year": info.year, "pages": int(p.get("n_pages") or 0),
                     "tables": int(p.get("n_tables_docling") or 0),
                     "chunks": int(c.get("n_chunks") or 0),
                     "table_chunks": int(c.get("n_table_chunks") or 0),
                     "row_chunks": int(c.get("n_row_chunks") or 0)})
    df = pd.DataFrame(rows)
    meta_path = indexes / "docling" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return OverviewStats(
        n_companies=df["company_id"].nunique(), n_reports=len(df),
        n_pages=int(df["pages"].sum()), n_tables=int(df["tables"].sum()),
        n_chunks=int(df["chunks"].sum()), n_table_chunks=int(df["table_chunks"].sum()),
        n_kpis=len(load_kpi_defs()), index_ready=bool(meta), per_report=df,
        embedding_model=meta.get("embedding_model"))


# ------------------------------------------------------------------ extracted KPIs


EXTRACTION_COLUMNS = ["model", "report_id", "company_id", "company", "year", "kpi", "label",
                      "category", "found", "verified", "value", "unit", "reported_value",
                      "reported_unit", "page", "confidence", "quote", "definition",
                      "notes", "error", "fx_rate", "input_tokens", "output_tokens"]


def load_extractions(root: Path | None = None) -> pd.DataFrame:
    """All extracted KPIs as one row per (model, report, KPI)."""
    root = root or EXTRACTIONS_DIR
    defs = load_kpi_defs()
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/*.json")) if root.exists() else []:
        report = KPIReport.model_validate_json(path.read_text(encoding="utf-8"))
        for name, v in report.kpis.items():
            a = v.answer
            kd = defs.get(name)
            rows.append({
                "model": report.model, "report_id": report.report_id,
                "company_id": report.company_id, "company": report.company,
                "year": report.year, "kpi": name, "label": kd.label if kd else name,
                "category": kd.category if kd else "", "found": v.found,
                "verified": v.found and v.checks.passed,
                "value": v.normalized_value, "unit": v.normalized_unit,
                "reported_value": a.value if a else None, "reported_unit": a.unit if a else None,
                "page": v.source_page_start, "confidence": a.confidence if a else None,
                "quote": a.source_quote if a else None,
                "definition": a.definition_as_reported if a else None,
                "notes": a.notes if a else None, "error": v.error, "fx_rate": v.fx_rate,
                "input_tokens": v.input_tokens, "output_tokens": v.output_tokens})
    return pd.DataFrame(rows, columns=EXTRACTION_COLUMNS)


# ------------------------------------------------------------------ evaluation results


def load_eval_results(results_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """eval/results/*_summary.csv written by eval/run_eval.py (missing files skipped)."""
    from nordicpulse.config import PROJECT_ROOT

    d = results_dir or PROJECT_ROOT / "eval" / "results"
    return {name: pd.read_csv(d / f"{name}_summary.csv")
            for name in ("retrieval", "extraction") if (d / f"{name}_summary.csv").exists()}


# ------------------------------------------------------------------ search results


def chunk_body(text: str) -> str:
    """Chunk text without its context header line ("Company · Annual Report Y · ...")."""
    first, _, rest = text.partition("\n\n")
    return rest if HEADER_SEP in first and rest else text


_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][\w\-%/]*")
_STOP = {"the", "and", "for", "with", "from", "what", "were", "was", "how", "much", "many",
         "did", "does", "of", "in", "on", "to", "a", "an", "is", "are", "by", "per"}


def highlight_terms(query: str) -> list[str]:
    """Query words worth highlighting on the PDF page (no stop words, >= 3 chars)."""
    seen: list[str] = []
    for w in _WORD_RE.findall(query):
        if len(w) >= 3 and w.lower() not in _STOP and w.lower() not in (s.lower() for s in seen):
            seen.append(w)
    return seen[:8]


# ------------------------------------------------------------------ PDF pages


def pdf_path(report_id: str, raw: Path | None = None) -> Path:
    return (raw or RAW_DIR) / f"{report_id}.pdf"


def ensure_pdf(report_id: str, raw: Path | None = None) -> Path:
    """Local path of the report PDF, downloading it from the official URL in
    companies.yaml if it is missing (the PDFs are not in the git repository, so a fresh
    deployment fetches each one the first time a page of it is shown)."""
    path = pdf_path(report_id, raw)
    if path.exists():
        return path
    from nordicpulse.ingestion.download import download_report

    info = report_infos().get(report_id)
    company = next((c for c in load_companies() if info and c["id"] == info.company_id), None)
    url = company and (company["reports"].get(info.year) or company["reports"].get(
        str(info.year)))
    if not url:
        raise FileNotFoundError(path)
    try:
        return download_report(info.company_id, info.year, url, path.parent)
    except Exception as exc:  # noqa: BLE001 - network / server problems
        raise FileNotFoundError(f"{path} (download failed: {exc})") from exc


def render_pdf_page(report_id: str, page: int, highlights: tuple[str, ...] = (),
                    dpi: int = 110, raw: Path | None = None) -> tuple[bytes, int]:
    """PNG of one PDF page (1-based) with the given phrases highlighted.

    Returns (png bytes, number of highlights drawn). Raises FileNotFoundError if the PDF
    is neither available locally nor downloadable.
    """
    import pymupdf

    path = ensure_pdf(report_id, raw)
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            doc.authenticate("")  # owner-password-only PDFs (e.g. Vestas) open with ""
        if not 1 <= page <= doc.page_count:
            raise ValueError(f"{report_id} has {doc.page_count} pages, not {page}")
        pg = doc[page - 1]
        n = 0
        for phrase in highlights:
            for quad in pg.search_for(phrase, quads=True):
                pg.add_highlight_annot(quad)
                n += 1
        pix = pg.get_pixmap(dpi=dpi, annots=True)
        return pix.tobytes("png"), n
