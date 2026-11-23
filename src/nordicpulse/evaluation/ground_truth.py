"""Hand-labelled ground truth for the KPIs (eval/ground_truth/kpis_ground_truth.csv).

One row per (company, year, KPI). A person fills in ``value``, ``unit`` and
``source_page`` (the page number of the PDF file, as shown by the PDF viewer) by reading
the report; rows with an empty value are ignored. When the same figure is stated on several
pages (key-figures table and income statement), list them all: ``8;135``. ``write_template`` creates / extends
the file with an empty row for every report x KPI, keeping rows already filled in.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from nordicpulse.config import PROJECT_ROOT, load_companies
from nordicpulse.ingestion.chunking import report_infos
from nordicpulse.normalization.normalize import load_kpi_defs, normalize_kpi
from nordicpulse.normalization.units import UnitError

GT_CSV: Path = PROJECT_ROOT / "eval" / "ground_truth" / "kpis_ground_truth.csv"
FIELDS = ["company", "year", "kpi", "value", "unit", "currency", "period",
          "definition_as_reported", "source_page", "source_quote", "notes"]


@dataclass(frozen=True)
class GroundTruth:
    company_id: str
    year: int
    kpi: str
    value: float
    unit: str
    source_page: int | None  # first valid page
    definition: str = ""
    quote: str = ""
    notes: str = ""
    other_pages: tuple[int, ...] = ()  # further pages stating the same figure ("8;135")

    @property
    def report_id(self) -> str:
        return f"{self.company_id}_{self.year}"

    @property
    def pages(self) -> tuple[int, ...]:
        """Every page where the labelled figure is stated (any of them is a valid source)."""
        return ((self.source_page,) if self.source_page is not None else ()) + self.other_pages

    def normalized(self, target_currency: str = "EUR") -> float | None:
        """Value in the canonical unit (money in million target_currency), or None."""
        currency = next((c.get("reporting_currency") for c in load_companies()
                         if c["id"] == self.company_id), None)
        try:
            return normalize_kpi(self.kpi, self.value, self.unit, self.year,
                                 reporting_currency=currency,
                                 target_currency=target_currency).value
        except (UnitError, LookupError):
            return None


def _number(text: str) -> float:
    """Parse '184,732', '(1,234.5)', '-12', '45.5%'."""
    t = text.strip().replace(",", "").replace("%", "").replace(" ", "")
    negative = t.startswith("(") and t.endswith(")")
    value = float(t.strip("()"))
    return -value if negative else value


def _pages(text: str) -> list[int]:
    """'78' -> [78]; '8;135' or '8, 135' -> [8, 135]."""
    return [int(p) for p in text.replace(",", ";").split(";") if p.strip()]


def load_ground_truth(path: Path | None = None) -> list[GroundTruth]:
    """Filled-in rows only (non-empty value)."""
    path = path or GT_CSV
    if not path.exists():
        return []
    rows: list[GroundTruth] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh), start=2):
            if not (r.get("value") or "").strip():
                continue
            try:
                pages = _pages(r.get("source_page") or "")
                rows.append(GroundTruth(
                    company_id=r["company"].strip(), year=int(r["year"]), kpi=r["kpi"].strip(),
                    value=_number(r["value"]), unit=(r.get("unit") or "").strip(),
                    source_page=pages[0] if pages else None, other_pages=tuple(pages[1:]),
                    definition=(r.get("definition_as_reported") or "").strip(),
                    quote=(r.get("source_quote") or "").strip(),
                    notes=(r.get("notes") or "").strip()))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}, line {i}: {exc}") from exc
    return rows


def write_template(path: Path | None = None) -> tuple[Path, int]:
    """Add an empty row for every report x KPI not yet in the file. Returns (path, added)."""
    path = path or GT_CSV
    existing: list[dict[str, str]] = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as fh:
            existing = list(csv.DictReader(fh))
    have = {(r["company"], str(r["year"]), r["kpi"]) for r in existing}
    added = []
    for info in report_infos().values():
        for kpi in load_kpi_defs():
            key = (info.company_id, str(info.year), kpi)
            if key not in have:
                added.append({"company": info.company_id, "year": str(info.year), "kpi": kpi})
    rows = existing + added
    order = {k: i for i, k in enumerate(load_kpi_defs())}
    rows.sort(key=lambda r: (r["company"], r["year"], order.get(r["kpi"], 99)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({f: r.get(f, "") for f in FIELDS})
    return path, len(added)
