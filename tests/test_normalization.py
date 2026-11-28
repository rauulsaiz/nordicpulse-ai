"""Tests for nordicpulse.normalization (units, FX, KPI normalization, ratios).

FX tests use a small synthetic rate table, so they do not depend on the downloaded file.
"""

import pytest

from nordicpulse.normalization.currency import FxError, FxRates
from nordicpulse.normalization.normalize import load_kpi_defs, normalize_kpi
from nordicpulse.normalization.ratios import RATIOS, RatioError, calculate_ratio
from nordicpulse.normalization.units import (UnitError, convert_scale, normalize_value,
                                             parse_money_unit)


@pytest.fixture
def rates() -> FxRates:
    return FxRates({
        "DKK": [("2024-01-02", 7.40), ("2024-06-28", 7.50), ("2024-12-31", 7.45)],
        "USD": [("2024-01-02", 1.00), ("2024-12-31", 1.20)],
    })


@pytest.mark.parametrize("unit, currency, scale", [
    ("DKK million", "DKK", 1e6), ("DKKm", "DKK", 1e6), ("mDKK", "DKK", 1e6),
    ("EUR m", "EUR", 1e6), ("EURbn", "EUR", 1e9), ("DKK bn", "DKK", 1e9),
    ("USD '000", "USD", 1e3), ("EUR", "EUR", 1.0), ("EUR mio.", "EUR", 1e6),
])
def test_parse_money_unit(unit: str, currency: str, scale: float) -> None:
    mu = parse_money_unit(unit)
    assert (mu.currency, mu.scale) == (currency, scale)


def test_parse_money_unit_default_and_errors() -> None:
    assert parse_money_unit("million", default_currency="dkk").currency == "DKK"
    with pytest.raises(UnitError):
        parse_money_unit("million")  # no currency at all
    with pytest.raises(UnitError):
        parse_money_unit("EUR/DKK")
    with pytest.raises(UnitError):
        parse_money_unit("DKK zillion")


@pytest.mark.parametrize("value, unit, dim, expected, out_unit", [
    (2.5, "DKK bn", "money", 2500, "million DKK"),
    (1500, "EUR thousand", "money", 1.5, "million EUR"),
    (12.3, "ktCO2e", "emissions", 12300, "tCO2e"),
    (4, "tonnes CO₂e", "emissions", 4, "tCO2e"),
    (1.2, "MtCO2e", "emissions", 1.2e6, "tCO2e"),
    (1.8, "million tCO2e", "emissions", 1.8e6, "tCO2e"),
    (250, "thousand tonnes CO2e", "emissions", 250e3, "tCO2e"),
    (3, "thousand MWh", "energy", 3000, "MWh"),
    (120, "1,000 tCO2e", "emissions", 120e3, "tCO2e"),
    (108, "1,000 t CO2e", "emissions", 108e3, "tCO2e"),
    (3.6, "GJ", "energy", 1.0, "MWh"),
    (2, "GWh", "energy", 2000, "MWh"),
    (45.5, "%", "percent", 45.5, "%"),
    (77.3, "thousand", "count", 77300, "number"),
    (3.1, "per million hours worked", "rate", 3.1, "per million hours worked"),
    # clarification in brackets (units as written by the LLM extractor)
    (77349, "Number (headcount)", "count", 77349, "number"),
    (36973, "Number (FTEs)", "count", 36973, "number"),
    (1, "1,000 t CO2e (kt CO2e)", "emissions", 1e3, "tCO2e"),
    (9.34, "Mt CO2e (million t CO2e)", "emissions", 9.34e6, "tCO2e"),
    (95, "% of energy consumption", "percent", 95, "%"),
    (35, "% of total energy consumption (renewable energy, all sources)", "percent", 35, "%"),
])
def test_normalize_value(value, unit, dim, expected, out_unit) -> None:
    n = normalize_value(value, unit, dim)
    assert n.value == pytest.approx(expected) and n.unit == out_unit


def test_normalize_value_rejects_unknown_units() -> None:
    with pytest.raises(UnitError):
        normalize_value(1, "barrels", "energy")
    with pytest.raises(UnitError):
        normalize_value(1, "kg", "emissions")
    with pytest.raises(UnitError):  # bracket parts that contradict each other
        normalize_value(1, "1,000 t CO2e (t CO2e)", "emissions")


def test_convert_scale() -> None:
    assert convert_scale(1.2, "billion", "million") == pytest.approx(1200)
    assert convert_scale(500, "thousand", "m") == pytest.approx(0.5)


def test_fx_average_year_end_and_cross_rate(rates: FxRates) -> None:
    assert rates.rate("DKK", 2024, "average").per_eur == pytest.approx(7.45)
    assert rates.rate("DKK", 2024, "year_end").per_eur == pytest.approx(7.45)
    assert rates.rate("USD", 2024, "average").per_eur == pytest.approx(1.10)
    assert rates.rate("EUR", 2024).per_eur == 1.0
    amount, rate = rates.convert(745, "DKK", "EUR", 2024, "average")
    assert amount == pytest.approx(100) and rate == pytest.approx(1 / 7.45)
    usd, _ = rates.convert(7.45, "DKK", "USD", 2024, "year_end")  # via EUR
    assert usd == pytest.approx(1.20)
    with pytest.raises(FxError):
        rates.rate("DKK", 2019)
    with pytest.raises(FxError):
        rates.rate("JPY", 2024)


def test_kpi_catalogue_is_consistent() -> None:
    defs = load_kpi_defs()
    assert {"revenue", "ebit", "scope1_emissions", "employees"} <= set(defs)
    for r in RATIOS.values():
        assert set(r.inputs) <= set(defs), r.name  # every ratio input is a known KPI


def test_normalize_kpi_flow_vs_stock(rates: FxRates) -> None:
    rev = normalize_kpi("revenue", 7.45, "DKK bn", 2024, target_currency="EUR", rates=rates)
    assert rev.value == pytest.approx(1000) and rev.unit == "million EUR"
    assert rev.fx_basis == "average" and rev.original_unit == "DKK bn"
    assets = normalize_kpi("total_assets", 7450, "million", 2024, reporting_currency="DKK",
                           target_currency="EUR", rates=rates)
    assert assets.fx_basis == "year_end" and assets.value == pytest.approx(1000)
    same = normalize_kpi("revenue", 5, "EURbn", 2024, target_currency="EUR", rates=rates)
    assert same.value == pytest.approx(5000) and same.fx_rate is None
    em = normalize_kpi("scope1_emissions", 2.0, "ktCO2e", 2024)
    assert em.value == pytest.approx(2000) and em.unit == "tCO2e"
    with pytest.raises(KeyError):
        normalize_kpi("happiness", 1, "%", 2024)


def test_ratios() -> None:
    r = calculate_ratio("ebit_margin", {"ebit": 30, "revenue": 120})
    assert r.value == pytest.approx(25) and r.unit == "%" and r.formula == "ebit / revenue x 100"
    ci = calculate_ratio("carbon_intensity", {"scope1_emissions": 300,
                                              "scope2_emissions_market": 100,
                                              "revenue": 200}, currency="EUR")
    assert ci.value == pytest.approx(2) and ci.unit == "tCO2e per million EUR revenue"
    rpe = calculate_ratio("revenue_per_employee", {"revenue": 50, "employees": 100})
    assert rpe.value == pytest.approx(500_000)
    with pytest.raises(RatioError):
        calculate_ratio("ebit_margin", {"ebit": 1})
    with pytest.raises(RatioError):
        calculate_ratio("ebit_margin", {"ebit": 1, "revenue": 0})
    with pytest.raises(RatioError):
        calculate_ratio("magic", {})


def test_compare_values() -> None:
    from nordicpulse.normalization.ratios import compare_values
    rows = {r.label: r for r in compare_values({"A": 120, "B": 100}, base="B")}
    assert rows["A"].difference == pytest.approx(20)
    assert rows["A"].percent_difference == pytest.approx(20)
    assert rows["A"].ratio_to_base == pytest.approx(1.2) and rows["A"].rank == 1
    assert rows["B"].percent_difference == 0 and rows["B"].rank == 2
    with pytest.raises(RatioError):
        compare_values({"A": 1})
    with pytest.raises(RatioError):
        compare_values({"A": 1, "B": 2}, base="C")
