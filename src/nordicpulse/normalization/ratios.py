"""Deterministic financial and ESG ratios from normalized KPI values.

Ratios are computed in code, never by the LLM, so they are exact and reproducible.
Inputs must already be normalized (see normalization.normalize): money in millions of
one currency, emissions in tCO2e, counts as plain numbers. Margins are currency-free;
intensity ratios (per million of revenue, per employee) depend on the revenue currency,
which is passed through to the result unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class RatioDef:
    name: str
    label: str
    numerator: tuple[str, ...]  # KPI names, summed
    denominator: str
    multiplier: float
    unit: str  # "{currency}" is replaced by the currency of the money inputs
    note: str = ""

    @property
    def inputs(self) -> tuple[str, ...]:
        return (*self.numerator, self.denominator)

    @property
    def formula(self) -> str:
        num = " + ".join(self.numerator)
        num = f"({num})" if len(self.numerator) > 1 else num
        mult = f" x {self.multiplier:g}" if self.multiplier != 1 else ""
        return f"{num} / {self.denominator}{mult}"


RATIOS: dict[str, RatioDef] = {r.name: r for r in [
    RatioDef("ebit_margin", "EBIT margin", ("ebit",), "revenue", 100, "%"),
    RatioDef("net_margin", "Net profit margin", ("net_profit",), "revenue", 100, "%"),
    RatioDef("equity_ratio", "Equity ratio", ("total_equity",), "total_assets", 100, "%"),
    RatioDef("return_on_equity", "Return on equity", ("net_profit",), "total_equity", 100, "%",
             note="simplified: year-end equity instead of average equity"),
    RatioDef("cash_conversion", "Operating cash flow / net profit",
             ("operating_cash_flow",), "net_profit", 1, "x"),
    RatioDef("carbon_intensity", "Scope 1+2 carbon intensity",
             ("scope1_emissions", "scope2_emissions_market"), "revenue", 1,
             "tCO2e per million {currency} revenue"),
    RatioDef("revenue_per_employee", "Revenue per employee", ("revenue",), "employees", 1e6,
             "{currency} per employee"),
]}


class RatioError(ValueError):
    """Unknown ratio, missing input or zero denominator."""


@dataclass(frozen=True)
class RatioResult:
    name: str
    value: float
    unit: str
    formula: str
    inputs: dict[str, float]
    note: str = ""


@dataclass(frozen=True)
class Comparison:
    label: str
    value: float
    rank: int                  # 1 = largest
    difference: float          # value - base value
    percent_difference: float | None  # (value - base) / |base| x 100; None if base is 0
    ratio_to_base: float | None       # value / base; None if base is 0


def compare_values(values: Mapping[str, float], base: str | None = None) -> list[Comparison]:
    """Compare values (same unit!) against a base value, e.g. two companies' revenue.

    ``base`` defaults to the first label. Example: {"Vestas": 120, "Ørsted": 100} with
    base "Ørsted" gives Vestas +20 (+20 %, 1.2x).
    """
    if len(values) < 2:
        raise RatioError("compare at least two values")
    base = base or next(iter(values))
    if base not in values:
        raise RatioError(f"base {base!r} is not one of {list(values)}")
    b = float(values[base])
    order = sorted(values, key=lambda k: -float(values[k]))
    return [Comparison(label=k, value=float(v), rank=order.index(k) + 1,
                       difference=float(v) - b,
                       percent_difference=None if b == 0 else (float(v) - b) / abs(b) * 100,
                       ratio_to_base=None if b == 0 else float(v) / b)
            for k, v in values.items()]


def calculate_ratio(name: str, values: Mapping[str, float],
                    currency: str | None = None) -> RatioResult:
    """Compute a named ratio from normalized KPI values (a mapping KPI name -> value)."""
    if name not in RATIOS:
        raise RatioError(f"unknown ratio {name!r}; available: {sorted(RATIOS)}")
    r = RATIOS[name]
    missing = [k for k in r.inputs if values.get(k) is None]
    if missing:
        raise RatioError(f"{name} needs {list(r.inputs)}; missing {missing}")
    den = float(values[r.denominator])
    if den == 0:
        raise RatioError(f"{name}: denominator {r.denominator} is zero")
    num = sum(float(values[k]) for k in r.numerator)
    unit = r.unit.replace("{currency}", currency or "currency")
    return RatioResult(name, num / den * r.multiplier, unit, r.formula,
                       {k: float(values[k]) for k in r.inputs}, r.note)
