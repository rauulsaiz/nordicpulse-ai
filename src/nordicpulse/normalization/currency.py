"""Deterministic currency conversion with ECB reference rates (no LLM involved).

Rates come from the European Central Bank's euro reference exchange rates (daily,
quoted as units of currency per 1 EUR), downloaded once from the ECB Data Portal API
and stored in ``data/fx/ecb_eur_rates.csv`` (committed, so results are reproducible):

    python -m nordicpulse.normalization.currency --download [--start 2023 --end 2025]

Which rate converts a value depends on what it measures:

* ``average``  - mean of the daily rates of the year, for flows over the year
                 (revenue, profit, cash flow);
* ``year_end`` - last rate of the year, for stocks at 31 December (assets, equity).

This conversion is only for comparing companies that report in different currencies;
it does not reproduce each company's own translation of foreign subsidiaries.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from nordicpulse.config import FX_DIR

log = logging.getLogger("nordicpulse.fx")

FxBasis = Literal["average", "year_end"]
FX_CSV: Path = FX_DIR / "ecb_eur_rates.csv"
ECB_CURRENCIES = ("DKK", "USD", "SEK", "NOK", "GBP")
# ECB Data Portal API, series EXR (exchange rates): Daily, <currencies> per EUR,
# spot (SP00), average (A). See https://data.ecb.europa.eu/help/api/data
ECB_URL = ("https://data-api.ecb.europa.eu/service/data/EXR/D.{currencies}.EUR.SP00.A"
           "?startPeriod={start}-01-01&endPeriod={end}-12-31&format=csvdata")


class FxError(LookupError):
    """No exchange rate available for the requested currency and year."""


@dataclass(frozen=True)
class FxRate:
    currency: str
    year: int
    basis: FxBasis
    per_eur: float  # units of `currency` for 1 EUR
    n_days: int


class FxRates:
    """Daily ECB rates (currency per EUR) with yearly average / year-end lookups."""

    def __init__(self, daily: dict[str, list[tuple[str, float]]], source: str = "") -> None:
        # currency -> [(ISO date, rate)], sorted by date
        self.daily = {c: sorted(v) for c, v in daily.items()}
        self.source = source

    @classmethod
    def load(cls, path: Path | None = None) -> "FxRates":
        path = path or FX_CSV
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Download the rates with "
                                    f"'python -m nordicpulse.normalization.currency --download'.")
        daily: dict[str, list[tuple[str, float]]] = {}
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                daily.setdefault(row["currency"], []).append((row["date"], float(row["per_eur"])))
        return cls(daily, source=str(path))

    def currencies(self) -> list[str]:
        return ["EUR", *sorted(self.daily)]

    def rate(self, currency: str, year: int, basis: FxBasis = "average") -> FxRate:
        """Units of ``currency`` per EUR for ``year`` (EUR itself is always 1)."""
        currency = currency.upper()
        if basis not in ("average", "year_end"):
            raise ValueError(f"basis must be 'average' or 'year_end', got {basis!r}")
        if currency == "EUR":
            return FxRate("EUR", year, basis, 1.0, 0)
        obs = [r for d, r in self.daily.get(currency, []) if d.startswith(f"{year}-")]
        if not obs:
            raise FxError(f"no ECB rate for {currency} in {year} (have: {self.currencies()})")
        value = statistics.fmean(obs) if basis == "average" else obs[-1]
        return FxRate(currency, year, basis, value, len(obs))

    def convert(self, amount: float, from_currency: str, to_currency: str, year: int,
                basis: FxBasis = "average") -> tuple[float, float]:
        """Return (converted amount, rate used as to_currency per from_currency)."""
        r_from = self.rate(from_currency, year, basis).per_eur
        r_to = self.rate(to_currency, year, basis).per_eur
        rate = r_to / r_from
        return amount * rate, rate


_default: FxRates | None = None


def default_rates() -> FxRates:
    """The rates in data/fx/ecb_eur_rates.csv, loaded once."""
    global _default
    if _default is None:
        _default = FxRates.load()
    return _default


def convert_currency(value: float, from_currency: str, to_currency: str, year: int,
                     basis: FxBasis = "average", rates: FxRates | None = None) -> float:
    """Convert an amount between currencies with the ECB rates of ``year``."""
    return (rates or default_rates()).convert(value, from_currency, to_currency, year, basis)[0]


# ------------------------------------------------------------------ download


def download_ecb_rates(start: int, end: int, currencies: tuple[str, ...] = ECB_CURRENCIES,
                       path: Path | None = None, timeout: float = 60) -> Path:
    """Download daily ECB reference rates and write date,currency,per_eur rows."""
    import requests

    path = path or FX_CSV
    url = ECB_URL.format(currencies="+".join(currencies), start=start, end=end)
    log.info("downloading %s", url)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    rows = []
    for rec in csv.DictReader(io.StringIO(resp.text)):
        if rec.get("OBS_VALUE"):
            rows.append((rec["TIME_PERIOD"], rec["CURRENCY"], rec["OBS_VALUE"]))
    if not rows:
        raise RuntimeError(f"ECB returned no observations for {url}")
    rows.sort()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "currency", "per_eur"])
        w.writerows(rows)
    tmp.replace(path)
    log.info("wrote %d rates to %s", len(rows), path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="ECB exchange rates for normalization.")
    parser.add_argument("--download", action="store_true", help="download the rates")
    parser.add_argument("--start", type=int, default=2023)
    parser.add_argument("--end", type=int, default=2025)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.download:
        download_ecb_rates(args.start, args.end)
    rates = FxRates.load()
    print(f"{'year':6s}" + "".join(f"{c + ' avg':>12s}{c + ' end':>12s}"
                                   for c in rates.currencies()[1:]))
    years = sorted({int(d[:4]) for v in rates.daily.values() for d, _ in v})
    for y in years:
        cells = []
        for c in rates.currencies()[1:]:
            cells.append(f"{rates.rate(c, y, 'average').per_eur:12.4f}"
                         f"{rates.rate(c, y, 'year_end').per_eur:12.4f}")
        print(f"{y:<6d}" + "".join(cells))
    print("(units of currency per 1 EUR, ECB reference rates)")


if __name__ == "__main__":
    main()
