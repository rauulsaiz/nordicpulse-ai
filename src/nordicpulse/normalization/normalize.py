"""Normalize extracted KPI values so companies and years can be compared.

Pipeline for one value (all deterministic):

1. look up the KPI in config/kpis.yaml to know its dimension (money, emissions, ...)
   and, for money, whether it is a flow (average FX rate) or a stock (year-end rate);
2. convert the unit to the canonical one (normalization.units), e.g. "DKK bn" -> million DKK,
   "ktCO2e" -> tCO2e;
3. for money, convert to the target currency with the ECB rates (normalization.currency).

The result keeps the original value, unit and the FX rate used, so every number shown to
a user can be traced back to what the report says.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from nordicpulse.config import CONFIG_DIR
from nordicpulse.normalization.currency import FxBasis, FxRates, default_rates
from nordicpulse.normalization.units import DIMENSIONS, Dimension, normalize_value

KPIS_YAML: Path = CONFIG_DIR / "kpis.yaml"


@dataclass(frozen=True)
class KpiDef:
    name: str
    label: str
    category: str
    dimension: Dimension
    description: str
    fx_basis: FxBasis | None = None
    queries: tuple[str, ...] = ()  # retrieval queries for extraction


@lru_cache(maxsize=4)
def load_kpi_defs(path: Path | None = None) -> dict[str, KpiDef]:
    """KPI name -> definition, from config/kpis.yaml."""
    with (path or KPIS_YAML).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    defs: dict[str, KpiDef] = {}
    for item in data["kpis"]:
        kd = KpiDef(name=item["name"], label=item["label"], category=item["category"],
                    dimension=item["dimension"], description=item["description"].strip(),
                    fx_basis=item.get("fx_basis"),
                    queries=tuple(item.get("queries") or ()))
        if kd.dimension not in DIMENSIONS:
            raise ValueError(f"{kd.name}: unknown dimension {kd.dimension!r}")
        if kd.dimension == "money" and kd.fx_basis not in ("average", "year_end"):
            raise ValueError(f"{kd.name}: money KPIs need fx_basis average|year_end")
        defs[kd.name] = kd
    return defs


@dataclass(frozen=True)
class NormalizedKPI:
    kpi: str
    value: float
    unit: str
    original_value: float
    original_unit: str
    year: int
    currency: str | None = None
    fx_rate: float | None = None  # target currency per original currency
    fx_basis: FxBasis | None = None

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def normalize_kpi(kpi: str, value: float, unit: str, year: int,
                  reporting_currency: str | None = None,
                  target_currency: str | None = None,
                  rates: FxRates | None = None) -> NormalizedKPI:
    """Normalize one reported KPI value.

    ``reporting_currency`` is used when a money unit names no currency (e.g. "million");
    ``target_currency`` (money only) converts with the ECB rate of ``year``, average or
    year-end according to the KPI definition. Without it, money stays in its currency.
    """
    defs = load_kpi_defs()
    if kpi not in defs:
        raise KeyError(f"unknown KPI {kpi!r}; see {KPIS_YAML}")
    kd = defs[kpi]
    norm = normalize_value(value, unit, kd.dimension, currency=reporting_currency)
    if kd.dimension != "money" or not target_currency \
            or target_currency.upper() == norm.currency:
        return NormalizedKPI(kpi, norm.value, norm.unit, value, unit, year, norm.currency)

    assert norm.currency is not None and kd.fx_basis is not None
    converted, rate = (rates or default_rates()).convert(
        norm.value, norm.currency, target_currency, year, kd.fx_basis)
    target = target_currency.upper()
    return NormalizedKPI(kpi, converted, f"million {target}", value, unit, year, target,
                         fx_rate=rate, fx_basis=kd.fx_basis)
