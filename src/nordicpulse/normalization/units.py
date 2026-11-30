"""Deterministic unit and scale handling (no LLM involved).

Annual reports state the same quantity in many ways: "DKK million", "EURm", "mDKK",
"DKK bn", "tCO2e", "ktCO2e", "GWh", "GJ" ... This module parses those unit strings and
converts values to one canonical unit per dimension:

    money      -> millions of the currency (currency conversion: normalization.currency)
    emissions  -> tonnes CO2e
    energy     -> MWh
    percent    -> %
    count      -> plain number
    rate       -> unchanged (bases such as "per million hours" are not converted)

Unknown units raise ``UnitError`` instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Dimension = Literal["money", "emissions", "energy", "percent", "count", "rate"]
DIMENSIONS: tuple[Dimension, ...] = ("money", "emissions", "energy", "percent", "count", "rate")

CANONICAL_UNIT: dict[Dimension, str] = {
    "money": "million {currency}",
    "emissions": "tCO2e",
    "energy": "MWh",
    "percent": "%",
    "count": "number",
    "rate": "as reported",
}

# ISO codes the project handles (ECB reference rates are quoted per EUR).
CURRENCIES = ("EUR", "DKK", "USD", "SEK", "NOK", "GBP")

# Scale words -> multiplier. Keys are lower-case, without dots or spaces.
SCALES: dict[str, float] = {
    "": 1.0, "unit": 1.0, "units": 1.0,
    "k": 1e3, "thousand": 1e3, "thousands": 1e3, "'000": 1e3, "000": 1e3,
    "1,000": 1e3, "1000": 1e3,  # table headers such as "1,000 tCO2e"
    "m": 1e6, "mn": 1e6, "mio": 1e6, "mill": 1e6, "million": 1e6, "millions": 1e6,
    "b": 1e9, "bn": 1e9, "billion": 1e9, "billions": 1e9, "mia": 1e9,
}

# Emission units -> tonnes CO2e.
EMISSION_UNITS: dict[str, float] = {
    "t": 1.0, "tonne": 1.0, "tonnes": 1.0, "ton": 1.0, "tons": 1.0, "tco2e": 1.0,
    "tco2": 1.0, "tonnesco2e": 1.0, "tonsco2e": 1.0, "tonnesco2": 1.0, "tco2eq": 1.0,
    "kt": 1e3, "ktco2e": 1e3, "ktco2": 1e3, "ktonnes": 1e3, "thousandtonnes": 1e3,
    "thousandtonnesco2e": 1e3, "000tonnes": 1e3, "000tco2e": 1e3, "'000tonnes": 1e3,
    "'000tco2e": 1e3,
    "mt": 1e6, "mtco2e": 1e6, "mtco2": 1e6, "milliontonnes": 1e6, "milliontonnesco2e": 1e6,
}

# Energy units -> MWh.
ENERGY_UNITS: dict[str, float] = {
    "kwh": 1e-3, "mwh": 1.0, "gwh": 1e3, "twh": 1e6,
    "gj": 1 / 3.6, "tj": 1e3 / 3.6, "pj": 1e6 / 3.6,
}

COUNT_UNITS = {"", "number", "no", "count", "employees", "people", "persons", "headcount",
               "fte", "ftes", "fulltimeequivalents"}
PERCENT_UNITS = {"%", "percent", "per cent", "pct"}


class UnitError(ValueError):
    """A unit string that cannot be interpreted for the given dimension."""


@dataclass(frozen=True)
class MoneyUnit:
    currency: str
    scale: float  # multiplier to single currency units (1e6 for "million")


def _compact(unit: str) -> str:
    """Lower-case, no spaces, dots or subscript digits ("tCO₂e" -> "tco2e")."""
    unit = unit.replace("₂", "2").replace("‘", "'").replace("’", "'")
    return re.sub(r"[\s.\-_]", "", unit.lower())


def parse_money_unit(unit: str, default_currency: str | None = None) -> MoneyUnit:
    """Parse money units such as "DKK million", "EURm", "mDKK", "DKK bn", "USD '000".

    The currency may come before or after the scale; ``default_currency`` is used when
    the unit has only a scale (e.g. "million", common in table headers).
    """
    raw = unit.strip()
    text = raw.upper().replace("’", "'")
    # Plain substring search: no scale word (million, bn, mio, ...) contains a currency
    # code, and "mDKK" / "EURm" glue the scale to the code.
    found = [c for c in CURRENCIES if c in text]
    if len(found) > 1:
        raise UnitError(f"several currencies in money unit {raw!r}: {found}")
    if found:
        currency = found[0]
        rest = text.replace(currency, " ", 1)
    elif default_currency:
        currency, rest = default_currency.upper(), text
    else:
        raise UnitError(f"no currency in money unit {raw!r} and no default currency")
    scale_key = re.sub(r"[\s.()]", "", rest.lower())
    if scale_key not in SCALES:
        raise UnitError(f"unknown scale {scale_key!r} in money unit {raw!r}")
    return MoneyUnit(currency, SCALES[scale_key])


@dataclass(frozen=True)
class Normalized:
    """A value converted to the canonical unit of its dimension (currency unchanged)."""

    value: float
    unit: str
    currency: str | None = None


def normalize_value(value: float, unit: str, dimension: Dimension,
                    currency: str | None = None) -> Normalized:
    """Convert ``value`` expressed in ``unit`` to the canonical unit of ``dimension``.

    For money, ``currency`` is the fallback when the unit names none; the result stays in
    that currency, in millions (use normalization.currency to change currency).
    """
    if dimension == "money":
        mu = parse_money_unit(unit, default_currency=currency)
        return Normalized(value * mu.scale / 1e6, f"million {mu.currency}", mu.currency)
    try:
        return _normalize_physical(value, unit, dimension)
    except UnitError:
        # Units with a clarification in brackets: "Number (headcount)",
        # "Mt CO2e (million t CO2e)". Accept them only if every part that parses
        # gives the same value, so "1,000 t (t CO2e)" still fails.
        parts = _bracket_parts(unit)
        results = []
        for part in parts:
            try:
                results.append(_normalize_physical(value, part, dimension))
            except UnitError:
                pass
        if not results or any(r != results[0] for r in results):
            raise
        return results[0]


def _bracket_parts(unit: str) -> list[str]:
    """'Mt CO2e (million t CO2e)' -> ['Mt CO2e', 'million t CO2e'] (empty parts dropped)."""
    m = re.fullmatch(r"\s*([^()]*?)\s*\(([^()]*)\)\s*", unit)
    return [p for p in (m.group(1), m.group(2)) if p.strip()] if m else []


def _normalize_physical(value: float, unit: str, dimension: Dimension) -> Normalized:
    """normalize_value for every dimension except money."""
    key = _compact(unit)
    if dimension == "emissions":
        return Normalized(value * _scaled_factor(key, EMISSION_UNITS, unit, "emissions"),
                          "tCO2e")
    if dimension == "energy":
        return Normalized(value * _scaled_factor(key, ENERGY_UNITS, unit, "energy"), "MWh")
    if dimension == "percent":
        # "%" may be followed by what it is a share of: "% of energy consumption".
        head = re.split(r"\s+(?:of|in)\s+|\s*\(", unit.strip().lower(), maxsplit=1)[0]
        if head not in PERCENT_UNITS and unit.strip().lower() not in PERCENT_UNITS:
            raise UnitError(f"unknown percent unit {unit!r}")
        return Normalized(value, "%")
    if dimension == "count":
        if key in COUNT_UNITS:
            return Normalized(value, "number")
        if key in {"thousand", "thousands", "k", "'000", "000"}:
            return Normalized(value * 1e3, "number")
        raise UnitError(f"unknown count unit {unit!r}")
    if dimension == "rate":
        return Normalized(value, unit.strip() or "as reported")
    raise UnitError(f"unknown dimension {dimension!r}")


# Scale words that may precede a physical unit: "million tCO2e", "thousand MWh".
_SCALE_WORDS = ("thousand", "million", "billion", "1,000", "1000", "'000", "000")


def _scaled_factor(key: str, table: dict[str, float], unit: str, what: str) -> float:
    """Factor of a compact unit key, allowing a leading scale word ("milliontco2e")."""
    if key in table:
        return table[key]
    for word in _SCALE_WORDS:
        rest = key[len(word):].lstrip("s")  # "millions" -> "million"
        if key.startswith(word) and rest in table:
            return SCALES[word] * table[rest]
    raise UnitError(f"unknown {what} unit {unit!r}")


def convert_scale(value: float, from_scale: str, to_scale: str) -> float:
    """Convert between scales, e.g. convert_scale(1.2, "billion", "million") == 1200."""
    a, b = _compact(from_scale), _compact(to_scale)
    for s in (a, b):
        if s not in SCALES:
            raise UnitError(f"unknown scale {s!r}")
    return value * SCALES[a] / SCALES[b]
